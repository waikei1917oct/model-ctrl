from __future__ import annotations

import threading
from pathlib import Path

from textual import events
from textual.app import ComposeResult
from textual.screen import Screen
from textual.widgets import (
    Header,
    Footer,
    Static,
    DataTable,
    Input,
)
from textual.containers import Horizontal, Vertical
from textual.binding import Binding

from tui.view_helpers import (
    fmt_bytes,
    framework_dir_line,
    framework_info_lines,
    model_profile_label,
)
from tui.system_screen import SystemScreen


# ---------------------------------------------------------------------------
# Model Run Profile Screen
# ---------------------------------------------------------------------------

_PROFILE_FIELDS = [
    ("name",           "Profile name (e.g. daily, coding, creative)"),
    ("context_size",   "Context window -c  (tokens, e.g. 65536)"),
    ("max_tokens",     "Max output tokens -n  (e.g. 1024)"),
    ("gpu_layers",     "GPU layers -ngl  (e.g. 80, or 0 for CPU)"),
    ("temp",           "Temperature --temp  (e.g. 0.7)"),
    ("top_p",          "Top-p --top-p  (e.g. 0.95)"),
    ("top_k",          "Top-k --top-k  (e.g. 40, or 0 to disable)"),
    ("min_p",          "Min-p --min-p  (e.g. 0.05, or 0 to disable)"),
    ("repeat_penalty", "Repeat penalty --repeat-penalty  (e.g. 1.05)"),
]


class ModelInstanceScreen(Screen):
    """Manage a single model instance and its run profiles."""

    COMMANDS = [
        "/profile",
        "/test",
        "/back",
        "/q",
        "/quit",
        "/exit",
    ]

    BINDINGS = [
        Binding("slash", "focus_command", "Command"),
        Binding("q", "pop_screen", "Back"),
    ]

    def __init__(self, model_name: str, model_path: str | None = None, framework_name: str | None = None) -> None:
        super().__init__()
        self._model_name = model_name
        self._model_path = model_path
        self._framework_name = framework_name
        self._instance = None
        self._cfg = None
        self._input_step: int = 0
        self._input_values: dict[str, str] = {}
        self._editing_profile: str | None = None
        self._active = False
        self._editing_extra_args = False
        self._busy = False
        self._test_proc = None
        self._progress_lines: list[str] = []
        self._saved_server_cmd: list[str] | None = None
        self._suggestion_items: list[str] = []
        self._suggestion_index: int = 0
        self._suggestion_prefix: str | None = None

    def compose(self) -> ComposeResult:
        yield Header(show_clock=True)
        yield Footer()
        with Vertical(id="profile-layout"):
            yield Static(
                f"[bold cyan]Model Instance — {self._model_name}[/bold cyan]",
                classes="panel-title",
            )
            yield Static("", id="instance-detail", classes="panel")
            yield Static("", id="profile-detail", classes="panel")
            yield Static("", id="extra-args-display", classes="panel")
            yield Static("", id="profile-test-result", classes="hidden")
            yield Static("[bold]Profiles[/bold]", classes="section-title")
            yield DataTable(id="profiles-table")
            yield Static(
                "/profile add <name>\n/profile edit <name>\n/profile delete <name>\n/profile set_default <name>\n/test <profile>\n/q  /quit  /exit",
                id="profile-command-help",
                classes="panel",
            )
            yield Static("", id="profile-command-status", classes="info-line-dim")
            yield Input(placeholder="/profile", id="profile-command-input")
            yield Static("", id="profile-command-suggestions", classes="hidden")
            yield Input(placeholder="", id="profile-input", classes="hidden")

    def on_mount(self) -> None:
        table = self.query_one("#profiles-table", DataTable)
        table.cursor_type = "row"
        table.add_columns(
            "Profile", "Context (-c)", "Max Tokens (-n)",
            "GPU Layers (-ngl)", "Temp", "Top-p", "Top-k", "Min-p", "Repeat Penalty", "Default",
        )
        self._refresh()
        self.query_one("#profile-command-input", Input).focus()

    def on_key(self, event: events.Key) -> None:
        focused = self.app.focused
        if not isinstance(focused, Input) or focused.id != "profile-command-input":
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
        result = self.app.system.llm.run_action(
            "get_model_instance",
            {"framework_name": self._framework_name, "model_name": self._model_name},
        )
        instance = result.data["instance"] if result.ok else None
        cfg = result.data["config"] if result.ok else None
        self._instance = instance
        self._cfg = cfg
        if instance:
            status = "[green]ACTIVE[/green]" if instance.is_active else "[dim]inactive[/dim]"
            size_text = fmt_bytes(instance.size_bytes)
            default_profile = instance.default_profile or "[dim]none[/dim]"
            path_text = instance.full_path or "[dim]N/A[/dim]"
            self.query_one("#instance-detail", Static).update(
                "\n".join(
                    [
                        f"[bold]Instance:[/bold] {instance.name}",
                        f"[bold]Framework:[/bold] {instance.framework}",
                        f"[bold]Status:[/bold] {status}",
                        f"[bold]Size:[/bold] {size_text}",
                        f"[bold]Path:[/bold] {path_text}",
                        f"[bold]Default Profile:[/bold] {default_profile}",
                        f"[bold]Profiles:[/bold] {instance.profile_count}",
                    ]
                )
            )
            self._model_path = instance.full_path
        else:
            self.query_one("#instance-detail", Static).update("[red]Instance unavailable[/red]")
        table = self.query_one("#profiles-table", DataTable)
        table.clear()
        extra_display = self.query_one("#extra-args-display", Static)
        if cfg and cfg.extra_args:
            flags = " ".join(cfg.extra_args)
            extra_display.update(f"[bold]Extra flags:[/bold] [yellow]{flags}[/yellow]")
        else:
            extra_display.update("[dim]No extra flags[/dim]")
        if cfg is None or not cfg.profiles:
            self.query_one("#profile-detail", Static).update(
                "[dim]No profiles yet — use /profile add <name>.[/dim]"
            )
            return
        for pname, p in cfg.profiles.items():
            marker = "[green]★[/green]" if pname == cfg.default_profile else ""
            table.add_row(
                pname,
                str(p.context_size),
                str(p.max_tokens),
                str(p.gpu_layers),
                str(p.temp),
                str(p.top_p),
                str(p.top_k),
                str(p.min_p),
                str(p.repeat_penalty),
                marker,
            )
        default = cfg.get_default()
        if default:
            args = " ".join(default.to_args())
            self.query_one("#profile-detail", Static).update(
                f"[bold]Default profile args:[/bold]\n[dim]{args}[/dim]"
            )

    def _get_selected_profile_name(self) -> str | None:
        table = self.query_one("#profiles-table", DataTable)
        cfg = self._cfg
        if cfg is None:
            return None
        names = list(cfg.profiles.keys())
        row = table.cursor_row
        if 0 <= row < len(names):
            return names[row]
        return None

    def _start_input_sequence(self, editing_profile: str | None) -> None:
        self._editing_profile = editing_profile
        self._input_values = {}
        self._input_step = 0
        self._active = True
        existing: dict[str, str] = {}
        if editing_profile:
            cfg = self._cfg
            if cfg:
                p = cfg.profiles.get(editing_profile)
                if p:
                    existing = {
                        "name": p.name,
                        "context_size": str(p.context_size),
                        "max_tokens": str(p.max_tokens),
                        "gpu_layers": str(p.gpu_layers),
                        "temp": str(p.temp),
                        "top_p": str(p.top_p),
                        "top_k": str(p.top_k),
                        "min_p": str(p.min_p),
                        "repeat_penalty": str(p.repeat_penalty),
                    }
        self._existing_defaults = existing
        self._prompt_step()

    def _prompt_step(self) -> None:
        field, hint = _PROFILE_FIELDS[self._input_step]
        inp = self.query_one("#profile-input", Input)
        default_val = self._existing_defaults.get(field, "")
        inp.placeholder = f"{hint}  (current: {default_val})" if default_val else hint
        inp.value = default_val
        inp.remove_class("hidden")
        inp.focus()

    def on_input_submitted(self, event: Input.Submitted) -> None:
        if event.input.id == "profile-command-input":
            if self._suggestion_items and self._suggestion_prefix:
                self._apply_selected_suggestion_to_input()
                self._clear_command_suggestions()
                event.input.focus()
                return
            self._handle_command_submit(event.value.strip())
            return
        if self._editing_extra_args:
            self._editing_extra_args = False
            inp = self.query_one("#profile-input", Input)
            inp.add_class("hidden")
            raw = event.value.strip()
            args = raw.split() if raw else []
            result = self.app.system.llm.run_action(
                "set_model_extra_args",
                {"model_name": self._model_name, "extra_args": args},
            )
            self.notify(result.message if result.ok else f"Error: {result.error}", severity="information" if result.ok else "error")
            self._refresh()
            return
        if not self._active:
            return
        value = event.value.strip()
        inp = self.query_one("#profile-input", Input)
        field, _ = _PROFILE_FIELDS[self._input_step]
        if not value and self._editing_profile:
            value = self._existing_defaults.get(field, "")
        if not value:
            self.notify(f"'{field}' is required", severity="warning")
            self._prompt_step()
            return
        self._input_values[field] = value
        self._input_step += 1
        inp.value = ""
        if self._input_step < len(_PROFILE_FIELDS):
            self._prompt_step()
        else:
            inp.add_class("hidden")
            self._active = False
            self._save_profile()

    def _handle_command_submit(self, value: str) -> None:
        inp = self.query_one("#profile-command-input", Input)
        status = self.query_one("#profile-command-status", Static)
        inp.value = ""
        self._clear_command_suggestions()
        if not value:
            return
        command, _, remainder = value.partition(" ")
        command = command.lower()
        arg = remainder.strip()

        if command in {"/back", "/q", "/quit", "/exit"}:
            self.app.pop_screen()
            return

        if command == "/profile":
            subcommand, _, name = arg.partition(" ")
            subcommand = subcommand.lower().strip()
            name = name.strip()
            if subcommand == "add":
                if not name:
                    status.update("Usage: /profile add <name>")
                    return
                self._existing_defaults = {"name": name}
                self._start_input_sequence(editing_profile=None)
                status.update(f"Creating profile: {name}")
                return
            if subcommand == "edit":
                if not name:
                    status.update("Usage: /profile edit <name>")
                    return
                if not self._profile_exists(name):
                    status.update(f"Profile not found: {name}")
                    return
                self._start_input_sequence(editing_profile=name)
                status.update(f"Editing profile: {name}")
                return
            if subcommand == "delete":
                if not name:
                    status.update("Usage: /profile delete <name>")
                    return
                self._delete_profile(name)
                status.update(f"Deleted profile: {name}")
                return
            if subcommand == "set_default":
                if not name:
                    status.update("Usage: /profile set_default <name>")
                    return
                self._set_default_profile(name)
                status.update(f"Default profile -> {name}")
                return
            status.update("Usage: /profile add|edit|delete|set_default <name>")
            return

        if command == "/test":
            if not arg:
                status.update("Usage: /test <profile-name>")
                return
            self._start_profile_test(arg)
            status.update(f"Testing profile: {arg}")
            return

        status.update(f"Unknown command: {value}")

    def _save_profile(self) -> None:
        result = self.app.system.llm.run_action(
            "save_model_profile",
            {
                "model_name": self._model_name,
                "profile": self._input_values,
                "old_name": self._editing_profile,
                "model_path": self._model_path,
                "auto_restart_if_default": True,
            },
        )
        self.notify(result.message if result.ok else f"Invalid value: {result.error}", severity="information" if result.ok else "error")
        self._refresh()

    def _delete_profile(self, name: str) -> None:
        result = self.app.system.llm.run_action(
            "delete_model_profile",
            {"model_name": self._model_name, "profile_name": name},
        )
        self.notify(result.message if result.ok else f"Error: {result.error}", severity="information" if result.ok else "error")
        self._refresh()

    def _set_default_profile(self, name: str) -> None:
        result = self.app.system.llm.run_action(
            "set_default_model_profile",
            {
                "model_name": self._model_name,
                "profile_name": name,
                "model_path": self._model_path,
                "auto_restart_if_default": True,
            },
        )
        self.notify(result.message if result.ok else f"Error: {result.error}", severity="information" if result.ok else "error")
        self._refresh()

    def _start_profile_test(self, profile_name: str) -> None:
        if self._busy:
            self.notify("Test already running — press k to stop it first", severity="warning")
            return
        if not self._model_path:
            self.notify("No model path available (ollama models cannot be tested this way)", severity="warning")
            return
        if not self._profile_exists(profile_name):
            self.notify(f"Profile '{profile_name}' not found", severity="warning")
            return
        self._busy = True
        self._test_proc = None
        self._progress_lines = []
        result_box = self.query_one("#profile-test-result", Static)
        result_box.remove_class("hidden")
        result_box.update("[yellow]Preparing test ... [dim](k = stop)[/dim][/yellow]")

        def progress_cb(msg: str) -> None:
            from rich.markup import escape

            def _update() -> None:
                self._progress_lines.append(escape(msg))
                visible = self._progress_lines[-12:]
                body = "\n".join(f"[yellow]{l}[/yellow]" for l in visible)
                self.query_one("#profile-test-result", Static).update(
                    body + "\n[dim](k = stop)[/dim]"
                )

            self.app.call_from_thread(_update)

        def on_proc(proc) -> None:
            self._test_proc = proc

        def worker() -> None:
            result = self.app.system.llm.run_action(
                "test_model_profile",
                {
                    "model_name": self._model_name,
                    "profile_name": profile_name,
                    "model_path": self._model_path,
                    "progress_cb": progress_cb,
                    "on_proc": on_proc,
                },
            )
            if result.ok:
                self.app.call_from_thread(
                    self._on_test_done,
                    result.data["success"],
                    result.data["message"],
                )
            else:
                self.app.call_from_thread(self._on_test_done, False, result.error or "test failed")

        threading.Thread(target=worker, daemon=True).start()

    def action_stop_test(self) -> None:
        if not self._busy:
            self.notify("No test is running", severity="warning")
            return
        proc = self._test_proc
        if proc is not None:
            try:
                proc.kill()
            except Exception:
                pass
        self._test_proc = None
        self._busy = False
        result_box = self.query_one("#profile-test-result", Static)
        result_box.update("[yellow]Test stopped by user.[/yellow]")
        self.notify("Test stopped", severity="warning")

    def _on_test_done(self, success: bool, message: str) -> None:
        if not self._busy:
            return
        self._busy = False
        self._test_proc = None
        result_box = self.query_one("#profile-test-result", Static)

        from rich.markup import escape
        log_tail = "\n".join(
            f"[dim]{l}[/dim]" for l in self._progress_lines[-8:]
        )
        sep = "\n─────\n" if log_tail else ""

        if not success:
            result_box.update(
                f"{log_tail}{sep}[red]FAIL — model could not load (OOM)[/red]\n[dim]{escape(message)}[/dim]"
            )
            self.notify("Test FAILED — model could not load", severity="error")
        elif message.startswith("WARN"):
            result_box.update(
                f"{log_tail}{sep}[yellow]WARN — loaded with OOM warnings[/yellow]\n[dim]{escape(message)}[/dim]"
            )
            self.notify("OOM warnings detected — try reducing -c or -ngl", severity="warning")
        elif message.startswith("CLEAN"):
            result_box.update(
                f"{log_tail}{sep}[green]CLEAN — no OOM[/green]\n[dim]{escape(message)}[/dim]"
            )
            self.notify("Profile is clean — no OOM warnings", severity="information")
        else:
            result_box.update(f"{log_tail}{sep}[yellow]{escape(message)}[/yellow]")
            self.notify(message[:80], severity="warning")

    def action_pop_screen(self) -> None:
        self.app.pop_screen()

    def action_focus_command(self) -> None:
        self.query_one("#profile-command-input", Input).focus()

    def _profile_names(self) -> list[str]:
        cfg = self._cfg
        if cfg is None or not cfg.profiles:
            return []
        return list(cfg.profiles.keys())

    def _profile_exists(self, name: str) -> bool:
        return name in self._profile_names()

    def _set_command_suggestions(
        self,
        items: list[str],
        *,
        selected_index: int = 0,
        prefix: str | None = None,
    ) -> None:
        self._suggestion_items = items
        self._suggestion_prefix = prefix
        self._suggestion_index = max(0, min(selected_index, len(items) - 1)) if items else 0
        suggestions = self.query_one("#profile-command-suggestions", Static)
        lines = []
        for index, item in enumerate(items):
            lines.append(f"[reverse]{item}[/reverse]" if index == self._suggestion_index else item)
        suggestions.update("\n".join(lines))
        suggestions.remove_class("hidden")

    def _clear_command_suggestions(self) -> None:
        self._suggestion_items = []
        self._suggestion_index = 0
        self._suggestion_prefix = None
        suggestions = self.query_one("#profile-command-suggestions", Static)
        suggestions.update("")
        suggestions.add_class("hidden")

    def _move_suggestion_selection(self, delta: int) -> bool:
        if not self._suggestion_items:
            return False
        self._suggestion_index = (self._suggestion_index + delta) % len(self._suggestion_items)
        self._set_command_suggestions(
            self._suggestion_items,
            selected_index=self._suggestion_index,
            prefix=self._suggestion_prefix,
        )
        self._apply_selected_suggestion_to_input()
        return True

    def _apply_selected_suggestion_to_input(self) -> None:
        if not self._suggestion_items or self._suggestion_prefix is None:
            return
        inp = self.query_one("#profile-command-input", Input)
        inp.value = f"{self._suggestion_prefix}{self._suggestion_items[self._suggestion_index]}"
        inp.cursor_position = len(inp.value)

    def _autocomplete_command(self, inp: Input) -> None:
        current = inp.value.strip()
        status = self.query_one("#profile-command-status", Static)
        if not current:
            inp.value = "/"
            inp.cursor_position = len(inp.value)
            self._clear_command_suggestions()
            return
        lowered = current.lower()
        if lowered.startswith("/profile edit "):
            self._autocomplete_profile_name(inp, "/profile edit ")
            return
        if lowered.startswith("/profile delete "):
            self._autocomplete_profile_name(inp, "/profile delete ")
            return
        if lowered.startswith("/profile set_default "):
            self._autocomplete_profile_name(inp, "/profile set_default ")
            return
        if lowered.startswith("/test "):
            self._autocomplete_profile_name(inp, "/test ")
            return
        profile_commands = [
            "/profile add ",
            "/profile edit ",
            "/profile delete ",
            "/profile set_default ",
        ]
        if lowered.startswith("/profile"):
            matches = [cmd for cmd in profile_commands if cmd.startswith(lowered)]
            if not matches:
                self._clear_command_suggestions()
                status.update(f"No command match for: {current}")
                return
            if len(matches) == 1:
                inp.value = matches[0]
                inp.cursor_position = len(inp.value)
                self._set_command_suggestions([matches[0]])
                return
            common = self._common_prefix(matches)
            if common and common != lowered:
                inp.value = common
                inp.cursor_position = len(inp.value)
            self._set_command_suggestions(matches)
            return
        matches = [command for command in self.COMMANDS if command.startswith(lowered)]
        if not matches:
            self._clear_command_suggestions()
            status.update(f"No command match for: {current}")
            return
        if len(matches) == 1:
            suffix = " " if matches[0] in {"/profile", "/test"} else ""
            inp.value = matches[0] + suffix
            inp.cursor_position = len(inp.value)
            self._set_command_suggestions([matches[0] + suffix], prefix="")
            return
        common = self._common_prefix(matches)
        if common and common != lowered:
            inp.value = common
            inp.cursor_position = len(inp.value)
        self._set_command_suggestions(matches)

    def _autocomplete_profile_name(self, inp: Input, prefix: str) -> None:
        query = inp.value[len(prefix):]
        matches = [name for name in self._profile_names() if name.lower().startswith(query.lower())]
        if len(matches) == 1:
            inp.value = prefix + matches[0]
            inp.cursor_position = len(inp.value)
            self._set_command_suggestions(matches, prefix=prefix)
            return
        if matches:
            common = self._common_prefix(matches)
            if common and common.lower() != query.lower():
                inp.value = prefix + common
                inp.cursor_position = len(inp.value)
            self._set_command_suggestions(matches[:8], prefix=prefix)
            return
        self._clear_command_suggestions()
        self.query_one("#profile-command-status", Static).update(f"No profile match for: {query}")

    @staticmethod
    def _common_prefix(values: list[str]) -> str:
        prefix = values[0]
        for value in values[1:]:
            while not value.startswith(prefix) and prefix:
                prefix = prefix[:-1]
        return prefix


# ---------------------------------------------------------------------------
# Framework Detail Screen
# ---------------------------------------------------------------------------

class FrameworkDetailScreen(Screen):
    COMMANDS = [
        "/model",
        "/delete",
        "/port",
        "/path",
        "/refresh",
        "/back",
        "/q",
        "/quit",
        "/exit",
    ]

    BINDINGS = [
        Binding("slash", "focus_command", "Command"),
        Binding("r", "refresh_detail", "Refresh"),
        Binding("q", "pop_screen", "Back"),
    ]

    def __init__(self, framework_name: str) -> None:
        super().__init__()
        self._framework_name = framework_name
        self._framework = None
        self._input_mode: str | None = None
        self._pending_model_dir: str | None = None
        self._pending_purge_dir: str | None = None
        self._busy = False
        self._suggestion_items: list[str] = []
        self._suggestion_index: int = 0
        self._suggestion_command_prefix: str | None = None

    def compose(self) -> ComposeResult:
        yield Header(show_clock=True)
        yield Footer()
        with Vertical(id="fw-screen-layout"):
            with Horizontal(id="fw-shell-layout"):
                with Vertical(id="fw-main-column"):
                    yield Static("", id="fw-detail-info", classes="panel")
                    yield Static("", id="fw-progress", classes="hidden")
                    yield DataTable(id="models-table")
                with Vertical(id="fw-command-card", classes="panel"):
                    yield Static(
                        "/model [model]\n/delete [model]\n/port <port>\n/path\n/refresh\n/q  /quit  /exit",
                        id="fw-command-help",
                    )
                    yield Static("", id="fw-command-status", classes="info-line-dim")
            yield Input(placeholder="/model", id="fw-command-input")
            yield Static("", id="fw-command-suggestions", classes="hidden")
            yield Input(
                placeholder="Enter new path...",
                id="fw-path-input",
                classes="hidden",
            )

    def on_mount(self) -> None:
        self.query_one("#fw-detail-info", Static).border_title = "Framework"
        table = self.query_one("#models-table", DataTable)
        table.cursor_type = "row"
        table.border_title = "Available Models"
        table.add_columns("Name", "Size", "Framework", "Run Profile")
        self.query_one("#fw-command-card", Vertical).border_title = "Commands"
        self._refresh()
        self.query_one("#fw-command-input", Input).focus()

    def on_key(self, event: events.Key) -> None:
        focused = self.app.focused
        if not isinstance(focused, Input) or focused.id != "fw-command-input":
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

    def on_screen_resume(self) -> None:
        self._refresh()

    def _set_command_suggestions(
        self,
        items: list[str],
        *,
        selected_index: int = 0,
        command_prefix: str | None = None,
    ) -> None:
        self._suggestion_items = items
        self._suggestion_command_prefix = command_prefix
        self._suggestion_index = max(0, min(selected_index, len(items) - 1)) if items else 0
        suggestions = self.query_one("#fw-command-suggestions", Static)
        lines: list[str] = []
        for index, item in enumerate(items):
            if index == self._suggestion_index:
                lines.append(f"[reverse]{item}[/reverse]")
            else:
                lines.append(item)
        suggestions.update("\n".join(lines))
        suggestions.remove_class("hidden")

    def _clear_command_suggestions(self) -> None:
        self._suggestion_items = []
        self._suggestion_index = 0
        self._suggestion_command_prefix = None
        suggestions = self.query_one("#fw-command-suggestions", Static)
        suggestions.update("")
        suggestions.add_class("hidden")

    def _move_suggestion_selection(self, delta: int) -> bool:
        if not self._suggestion_items:
            return False
        self._suggestion_index = (self._suggestion_index + delta) % len(self._suggestion_items)
        self._set_command_suggestions(
            self._suggestion_items,
            selected_index=self._suggestion_index,
            command_prefix=self._suggestion_command_prefix,
        )
        self._apply_selected_suggestion_to_input()
        return True

    def _apply_selected_suggestion_to_input(self) -> None:
        if not self._suggestion_items:
            return
        if not self._suggestion_command_prefix:
            return
        inp = self.query_one("#fw-command-input", Input)
        selected = self._suggestion_items[self._suggestion_index]
        inp.value = f"{self._suggestion_command_prefix}{selected}"
        inp.cursor_position = len(inp.value)

    def _get_live_storage_dir(self) -> str | None:
        if self._framework and self._framework.model_dir:
            return str(self._framework.model_dir)
        return None

    def _refresh(self) -> None:
        result = self.app.system.llm.run_action("get_framework", {"framework_name": self._framework_name})
        if not result.ok:
            return
        entity = result.data["framework"]
        all_run_cfgs = result.data["all_run_configs"]
        saved_default = result.data["llamacpp_default"]
        self._framework = entity

        info = self.query_one("#fw-detail-info", Static)
        info.border_title = f"Framework: {entity.name}"

        live_dir = self._get_live_storage_dir()
        dir_line = framework_dir_line(live_dir, entity.model_dir or None)

        default_line = ""
        if self._framework_name == "llama.cpp":
            try:
                saved = saved_default
                if saved:
                    default_line = (
                        f"[bold]Default:[/bold] [cyan]{saved.get('model', '?')}[/cyan]"
                        f" / [green]{saved.get('profile', '?')}[/green]"
                    )
                else:
                    default_line = "[bold]Default:[/bold] [dim](not set)[/dim]"
            except Exception:
                default_line = ""

        info.update("\n".join(framework_info_lines(entity, dir_line, default_line)))

        table = self.query_one("#models-table", DataTable)
        table.clear()
        for model in entity.available_models:
            table.add_row(
                model.name,
                fmt_bytes(model.size_bytes),
                model.framework or "",
                model_profile_label(all_run_cfgs.get(model.name)),
            )

    def _guard_busy(self) -> bool:
        if self._busy:
            self.notify("Please wait — operation in progress", severity="warning")
            return True
        return False

    def action_delete_model(self) -> None:
        if self._guard_busy():
            return
        entity = self._framework
        if entity and entity.available_models:
            table = self.query_one("#models-table", DataTable)
            cursor_row = table.cursor_row
            if 0 <= cursor_row < len(entity.available_models):
                self._do_delete(entity.available_models[cursor_row].name)

    def action_change_port(self) -> None:
        if self._guard_busy():
            return
        self.query_one("#fw-command-status", Static).update("Usage: /port <new-port>")

    def action_set_model_dir(self) -> None:
        if self._guard_busy():
            return
        live_dir = self._get_live_storage_dir()
        self.query_one("#fw-command-status", Static).update(
            f"Usage: /path <new-dir>  current={live_dir or 'unknown'}"
        )

    def on_data_table_row_selected(self, event: DataTable.RowSelected) -> None:
        entity = self._framework
        if entity is None:
            return
        row = event.cursor_row
        if 0 <= row < len(entity.available_models):
            self._open_model_screen(entity.available_models[row])

    def action_edit_run_profile(self) -> None:
        model = self._get_selected_model()
        if model is None:
            self.notify("Select a model first", severity="warning")
            return
        self._open_model_screen(model)

    def action_set_default(self) -> None:
        if self._framework_name != "llama.cpp":
            self.notify("Set Default only applies to llama.cpp", severity="warning")
            return
        if self._guard_busy():
            return
        entity = self._framework
        if entity is None:
            return
        table = self.query_one("#models-table", DataTable)
        row = table.cursor_row
        if not (0 <= row < len(entity.available_models)):
            self.notify("Select a model first", severity="warning")
            return

        model = entity.available_models[row]

        self._busy = True
        progress = self.query_one("#fw-progress", Static)
        progress.update(f"[yellow]Updating service: {model.name} ...[/yellow]")
        progress.remove_class("hidden")

        def _worker() -> None:
            result = self.app.system.llm.run_action(
                "set_llamacpp_default",
                {"model_name": model.name},
            )
            def _done() -> None:
                self._busy = False
                progress.add_class("hidden")
                self._refresh()
                self.notify(result.message if result.ok else f"Error: {result.error}", severity="information" if result.ok else "error")
            self.app.call_from_thread(_done)

        threading.Thread(target=_worker, daemon=True).start()

    def on_input_submitted(self, event: Input.Submitted) -> None:
        if event.input.id == "fw-path-input":
            self._submit_path_input(event.value.strip())
            return
        if event.input.id != "fw-command-input":
            return
        if self._suggestion_items and self._suggestion_command_prefix:
            self._apply_selected_suggestion_to_input()
            self._clear_command_suggestions()
            event.input.focus()
            return
        self._clear_command_suggestions()
        value = event.value.strip()
        inp = self.query_one("#fw-command-input", Input)
        status = self.query_one("#fw-command-status", Static)
        inp.value = ""
        mode = self._input_mode

        if mode == "move_confirm":
            self._input_mode = None
            new_dir = self._pending_model_dir
            self._pending_model_dir = None
            if not new_dir:
                return
            move = value.lower() in ("y", "yes")
            self._start_move_thread(new_dir, move_existing=move)
            status.update(f"{'Moving' if move else 'Setting'} path...")
            return

        if mode == "purge_confirm":
            self._input_mode = None
            old_dir = self._pending_purge_dir
            self._pending_purge_dir = None
            if old_dir and value.lower() in ("y", "yes"):
                self._do_purge(old_dir)
                status.update("Purging old files ...")
            else:
                status.update("Purge skipped")
            return

        if not value:
            self._input_mode = None
            self._pending_model_dir = None
            self._clear_command_suggestions()
            return

        self._input_mode = None
        command, _, remainder = value.partition(" ")
        command = command.lower()
        arg = remainder.strip()

        if command in {"/back", "/q", "/quit", "/exit"}:
            self.app.pop_screen()
            return

        if command == "/refresh":
            self._refresh()
            status.update("Refreshed")
            return

        if command == "/port":
            if not arg:
                status.update("Usage: /port <new-port>")
                return
            try:
                new_port = int(arg)
            except ValueError:
                status.update("Invalid port number")
                return
            result = self.app.system.llm.run_action(
                "change_port",
                {"framework_name": self._framework_name, "port": new_port},
            )
            self.notify(result.message if result.ok else f"Error: {result.error}", severity="information" if result.ok else "error")
            status.update(result.message if result.ok else f"Error: {result.error}")
            self._refresh()
            return

        if command == "/path":
            if arg:
                self._handle_new_path(arg)
                return
            live_dir = self._get_live_storage_dir()
            path_inp = self.query_one("#fw-path-input", Input)
            path_inp.placeholder = f"Enter new path (current: {live_dir or 'unknown'})"
            path_inp.value = ""
            path_inp.remove_class("hidden")
            path_inp.focus()
            status.update("Enter new path, then press Enter")
            return

        if command == "/delete":
            target = arg or self._get_selected_model_name()
            if not target:
                status.update("Usage: /delete <model-name>  or select a row then /delete")
                return
            self._do_delete(target)
            status.update(f"Deleting {target} ...")
            return

        if command == "/model":
            target = arg or self._get_selected_model_name()
            if not target:
                status.update("Usage: /model <model-name>  or select a row")
                return
            model = self._find_model(target)
            if model is None:
                status.update(f"No model match for: {target}")
                return
            self._open_model_screen(model)
            return

        status.update(f"Unknown command: {value}")

    def _submit_path_input(self, value: str) -> None:
        status = self.query_one("#fw-command-status", Static)
        path_inp = self.query_one("#fw-path-input", Input)
        path_inp.value = ""
        path_inp.add_class("hidden")
        self.query_one("#fw-command-input", Input).focus()
        if not value:
            status.update("Path entry cancelled")
            return
        self._handle_new_path(value)

    def _handle_new_path(self, new_path: str) -> None:
        status = self.query_one("#fw-command-status", Static)
        live_dir = self._get_live_storage_dir()
        entity = self._framework
        has_models = entity and len(entity.available_models) > 0
        if has_models and live_dir and live_dir != new_path:
            self._pending_model_dir = new_path
            self._input_mode = "move_confirm"
            status.update(f"Move {len(entity.available_models)} model(s) to new path? type y or yes")
        else:
            self._start_move_thread(new_path, move_existing=False)
            status.update(f"Setting path -> {new_path}")

    def _autocomplete_command(self, inp: Input) -> None:
        current = inp.value.strip()
        status = self.query_one("#fw-command-status", Static)
        if not current:
            inp.value = "/"
            inp.cursor_position = len(inp.value)
            self._clear_command_suggestions()
            return

        lowered = current.lower()
        if lowered.startswith("/delete "):
            self._autocomplete_model_arg(inp, "/delete ")
            return

        if lowered.startswith("/model "):
            self._autocomplete_model_arg(inp, "/model ")
            return

        matches = [command for command in self.COMMANDS if command.startswith(lowered)]
        if not matches:
            self._clear_command_suggestions()
            status.update(f"No command match for: {current}")
            return
        if len(matches) == 1:
            inp.value = matches[0] + (" " if matches[0] in {"/delete", "/model"} else "")
            inp.cursor_position = len(inp.value)
            self._set_command_suggestions(
                [matches[0]],
                command_prefix="" if matches[0] not in {"/delete", "/model"} else matches[0] + " ",
            )
            return
        common = self._common_prefix(matches)
        if common and common != lowered:
            inp.value = common
            inp.cursor_position = len(inp.value)
        self._set_command_suggestions(matches)

    def _model_names(self) -> list[str]:
        if self._framework is None:
            return []
        return [model.name for model in self._framework.available_models]

    def _find_model(self, name: str):
        if self._framework is None:
            return None
        lowered = name.lower()
        for model in self._framework.available_models:
            if model.name.lower() == lowered:
                return model
        return None

    def _get_selected_model(self):
        entity = self._framework
        if entity is None:
            return None
        row = self.query_one("#models-table", DataTable).cursor_row
        if 0 <= row < len(entity.available_models):
            return entity.available_models[row]
        return None

    def _get_selected_model_name(self) -> str | None:
        model = self._get_selected_model()
        return model.name if model else None

    def _open_model_screen(self, model) -> None:
            self.app.push_screen(
                ModelInstanceScreen(
                    model.name,
                    model_path=model.full_path,
                    framework_name=self._framework_name,
                )
        )

    def _autocomplete_model_arg(self, inp: Input, command_prefix: str) -> None:
        prefix = inp.value[: len(command_prefix)]
        model_query = inp.value[len(command_prefix):]
        matches = [
            name for name in self._model_names()
            if name.lower().startswith(model_query.lower())
        ]
        if len(matches) == 1:
            inp.value = prefix + matches[0]
            inp.cursor_position = len(inp.value)
            self._set_command_suggestions(matches, command_prefix=command_prefix)
            return
        if matches:
            common = self._common_prefix(matches)
            if common and common.lower() != model_query.lower():
                inp.value = prefix + common
                inp.cursor_position = len(inp.value)
            self._set_command_suggestions(matches[:8], command_prefix=command_prefix)
            return
        self._clear_command_suggestions()
        self.query_one("#fw-command-status", Static).update(f"No model match for: {model_query}")

    @staticmethod
    def _common_prefix(values: list[str]) -> str:
        prefix = values[0]
        for value in values[1:]:
            while not value.startswith(prefix) and prefix:
                prefix = prefix[:-1]
        return prefix

    def _do_delete(self, name: str) -> None:
        try:
            result = self.app.system.llm.run_action(
                "delete_model",
                {"framework_name": self._framework_name, "model_name": name},
            )
            self._refresh()
            self.notify(result.message if result.ok else f"Error deleting model: {result.error}", severity="information" if result.ok else "error")
        except Exception as e:
            self.notify(f"Error deleting model: {e}", severity="error")

    def _do_purge(self, old_dir: str) -> None:
        try:
            result = self.app.system.llm.run_action(
                "purge_dir",
                {"framework_name": self._framework_name, "dir_path": old_dir},
            )
            self.notify(result.message if result.ok else f"Error purging: {result.error}", severity="information" if result.ok else "error")
            self._refresh()
        except Exception as e:
            self.notify(f"Error purging: {e}", severity="error")

    def _start_move_thread(self, new_dir: str, move_existing: bool) -> None:
        old_live_dir = self._get_live_storage_dir() if move_existing else None

        self._busy = True
        progress = self.query_one("#fw-progress", Static)
        progress.remove_class("hidden")
        progress.update("[yellow]Starting ...[/yellow]")

        def progress_cb(msg: str) -> None:
            self.app.call_from_thread(
                self.query_one("#fw-progress", Static).update,
                f"[yellow]{msg}[/yellow]",
            )

        def worker() -> None:
            result = self.app.system.llm.run_action(
                "set_model_dir",
                {
                    "framework_name": self._framework_name,
                    "new_dir": new_dir,
                    "move_existing": move_existing,
                    "progress_cb": progress_cb,
                },
            )
            error = None if result.ok else (result.error or "failed")
            self.app.call_from_thread(
                self._on_move_done, new_dir, move_existing, old_live_dir, error
            )

        threading.Thread(target=worker, daemon=True).start()

    def _on_move_done(
        self,
        new_dir: str,
        moved: bool,
        old_live_dir: str | None,
        error: str | None,
    ) -> None:
        self._busy = False
        progress = self.query_one("#fw-progress", Static)

        if error:
            progress.update(f"[red]Error: {error}[/red]")
            self.notify(f"Error: {error}", severity="error")
            self._refresh()
            return

        progress.add_class("hidden")
        action = "Moved" if moved else "Set"
        self.notify(f"{action} model dir → {new_dir}", severity="information")
        self._refresh()

        if moved and old_live_dir and old_live_dir != new_dir:
            from pathlib import Path as _Path
            old_path = _Path(old_live_dir)
            leftover = False
            if self._framework_name == "llama.cpp":
                leftover = bool(list(old_path.glob("**/*.gguf"))) if old_path.exists() else False
            elif self._framework_name == "ollama":
                leftover = (
                    (old_path / "blobs").exists()
                    and any((old_path / "blobs").iterdir())
                ) if old_path.exists() else False

            if leftover:
                self._pending_purge_dir = old_live_dir
                self._input_mode = "purge_confirm"
                self.query_one("#fw-command-status", Static).update(
                    f"Old files still at {old_live_dir} — delete? type y or yes"
                )
                self.query_one("#fw-command-input", Input).focus()

    def action_focus_command(self) -> None:
        inp = self.query_one("#fw-command-input", Input)
        inp.focus()
        if not inp.value:
            inp.value = "/"

    def action_refresh_detail(self) -> None:
        self._refresh()

    def action_pop_screen(self) -> None:
        self.app.pop_screen()


# ---------------------------------------------------------------------------
# LLM Screen
# ---------------------------------------------------------------------------

class LlmScreen(Screen):
    COMMANDS = [
        "/system",
        "/ollama",
        "/llamacpp",
        "/refresh",
        "/back",
        "/q",
        "/quit",
        "/exit",
    ]

    BINDINGS = [
        Binding("slash", "focus_command", "Command"),
        Binding("r", "refresh_frameworks", "Refresh"),
        Binding("q", "pop_screen", "Back"),
    ]

    def __init__(self) -> None:
        super().__init__()
        self._frameworks: list = []

    def compose(self) -> ComposeResult:
        yield Header(show_clock=True)
        yield Footer()
        with Vertical(id="llm-layout"):
            yield Static("LLM Management", classes="panel-title")
            yield Static("Framework summaries + slash navigation", classes="info-line-dim")
            with Horizontal(id="llm-summary-grid"):
                with Vertical(id="llm-framework-column"):
                    yield Static("", id="llm-summary-ollama", classes="llm-summary-panel")
                    yield Static("", id="llm-summary-llamacpp", classes="llm-summary-panel")
                yield Static("", id="llm-system-summary", classes="llm-summary-panel")
                yield Static(
                    "/system\n/ollama\n/llamacpp\n/refresh\n/back",
                    id="llm-command-help",
                    classes="llm-summary-panel",
                )
            yield Input(placeholder="/ollama", id="llm-command-input")
            yield Static("", id="llm-command-status", classes="info-line-dim")

    def on_mount(self) -> None:
        self.query_one("#llm-summary-ollama", Static).border_title = "ollama"
        self.query_one("#llm-summary-llamacpp", Static).border_title = "llama.cpp"
        self.query_one("#llm-system-summary", Static).border_title = "System"
        self.query_one("#llm-command-help", Static).border_title = "Commands"
        self._refresh()
        self.set_interval(10, self._live_refresh)
        self.query_one("#llm-command-input", Input).focus()

    def on_key(self, event: events.Key) -> None:
        if event.key != "tab":
            return
        focused = self.app.focused
        if not isinstance(focused, Input) or focused.id != "llm-command-input":
            return
        event.prevent_default()
        event.stop()
        self._autocomplete_command(focused)

    def _live_refresh(self) -> None:
        self._refresh()

    def _refresh(self) -> None:
        from datetime import datetime, timezone
        result = self.app.system.llm.run_action("get_dashboard")
        if not result.ok:
            self.query_one("#llm-command-status", Static).update(f"Error: {result.error}")
            return
        self._frameworks = result.data["frameworks"]
        host_summary = result.data["host_summary"]
        entities = {entity.name: entity for entity in self._frameworks}
        self.query_one("#llm-summary-ollama", Static).update(
            self._render_framework_summary(entities.get("ollama"), "/ollama")
        )
        self.query_one("#llm-summary-llamacpp", Static).update(
            self._render_framework_summary(entities.get("llama.cpp"), "/llamacpp")
        )
        self.query_one("#llm-system-summary", Static).update(
            self._render_system_summary(host_summary)
        )
        ts = datetime.now(timezone.utc).strftime("%H:%M:%S")
        self.sub_title = f"Live refresh every 10s — last: {ts} UTC"

    def _render_framework_summary(self, entity, command: str) -> str:
        if entity is None:
            return "not available"
        running = "[green]running[/green]" if entity.is_running else "[red]stopped[/red]"
        installed = "[green]yes[/green]" if entity.is_installed else "[yellow]no[/yellow]"
        lines = [
            f"command: {command}",
            f"running: {running}",
            f"installed: {installed}",
            f"port: {entity.port}",
            f"active: {entity.active_model or '-'}",
            f"models: {len(entity.available_models)}",
        ]
        if entity.model_dir:
            lines.append(f"dir: {entity.model_dir}")
        preview = [model.name for model in entity.available_models[:3]]
        if preview:
            lines.append("")
            lines.extend(preview)
        return "\n".join(lines)

    def _render_system_summary(self, summary: dict) -> str:
        return "\n".join(summary.get("items", []))

    def _autocomplete_command(self, inp: Input) -> None:
        current = inp.value.strip().lower()
        status = self.query_one("#llm-command-status", Static)
        if not current:
            inp.value = "/"
            inp.cursor_position = len(inp.value)
            status.update("")
            return

        matches = [command for command in self.COMMANDS if command.startswith(current)]
        if not matches:
            status.update(f"No command match for: {current}")
            return
        if len(matches) == 1:
            inp.value = matches[0]
            inp.cursor_position = len(inp.value)
            status.update(matches[0])
            return

        prefix = self._common_prefix(matches)
        if prefix and prefix != current:
            inp.value = prefix
            inp.cursor_position = len(inp.value)
            status.update("  ".join(matches))
            return

        status.update("  ".join(matches))

    @staticmethod
    def _common_prefix(values: list[str]) -> str:
        prefix = values[0]
        for value in values[1:]:
            while not value.startswith(prefix) and prefix:
                prefix = prefix[:-1]
        return prefix

    def on_input_submitted(self, event: Input.Submitted) -> None:
        if event.input.id != "llm-command-input":
            return
        command = event.value.strip().lower()
        event.input.value = ""
        status = self.query_one("#llm-command-status", Static)
        if command == "/ollama":
            self.app.push_screen(FrameworkDetailScreen("ollama"))
            status.update("Opened ollama")
        elif command in {"/system", "/svc", "/service"}:
            self.app.push_screen(SystemScreen())
            status.update("Opened system")
        elif command in {"/llamacpp", "/llama.cpp", "/llama"}:
            self.app.push_screen(FrameworkDetailScreen("llama.cpp"))
            status.update("Opened llama.cpp")
        elif command == "/refresh":
            self.action_refresh_frameworks()
            status.update("Refreshed framework summaries")
        elif command in {"/back", "/home", "/q", "/quit", "/exit"}:
            self.app.exit()
        elif command:
            status.update(f"Unknown command: {command}")

    def action_focus_command(self) -> None:
        inp = self.query_one("#llm-command-input", Input)
        inp.focus()
        if not inp.value:
            inp.value = "/"

    def action_refresh_frameworks(self) -> None:
        result = self.app.system.llm.run_action("refresh_frameworks")
        self._refresh()
        self.notify(result.message if result.ok else f"Error: {result.error}", severity="information" if result.ok else "error")

    def action_pop_screen(self) -> None:
        self.app.exit()
