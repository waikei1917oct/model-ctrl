"""view_helpers.py — Pure display helpers for the TUI.

All functions here are side-effect-free: they accept plain Python values and
return formatted strings or dicts.  No Textual widgets, no infrastructure
calls, no I/O.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from llm_management.entities import LlmFrameworkEntity, ModelRunConfig, ModelRunProfile


# ---------------------------------------------------------------------------
# Byte formatting
# ---------------------------------------------------------------------------

def fmt_bytes(n: int | None) -> str:
    """Return a human-readable byte count string, or 'N/A' for None."""
    if n is None:
        return "N/A"
    if n >= 1_073_741_824:
        return f"{n / 1_073_741_824:.1f} GB"
    if n >= 1_048_576:
        return f"{n / 1_048_576:.1f} MB"
    if n >= 1024:
        return f"{n / 1024:.1f} KB"
    return f"{n} B"


# ---------------------------------------------------------------------------
# Framework info-panel helpers
# ---------------------------------------------------------------------------

def framework_status_markup(is_running: bool) -> tuple[str, str]:
    """Return (Rich colour, label) for the running/stopped state."""
    return ("green", "RUNNING") if is_running else ("red", "STOPPED")


def framework_installed_markup(is_installed: bool) -> tuple[str, str]:
    """Return (Rich colour, label) for the installed/missing state."""
    return ("green", "YES") if is_installed else ("yellow", "NO")


def framework_dir_line(live_dir: str | None, configured_dir: str | None) -> str:
    """Build the model-directory display line for a framework info block."""
    if live_dir and configured_dir and live_dir != configured_dir:
        return (
            f"[bold]Model Dir (actual):[/bold]     [yellow]{live_dir}[/yellow]\n"
            f"[bold]Model Dir (configured):[/bold] [cyan]{configured_dir}[/cyan]  "
            f"[dim](not yet in effect — move models to apply)[/dim]"
        )
    if configured_dir:
        return f"[bold]Model Dir:[/bold] [cyan]{configured_dir}[/cyan]"
    return f"[bold]Model Dir:[/bold] [dim]{live_dir or '(default)'}[/dim]"


def framework_info_lines(
    entity: LlmFrameworkEntity,
    dir_line: str,
    default_line: str,
) -> list[str]:
    """Assemble the info-panel text lines for a framework entity."""
    status_color, status_text = framework_status_markup(entity.is_running)
    inst_color, inst_text = framework_installed_markup(entity.is_installed)
    lines = [
        f"[bold]Framework:[/bold] {entity.name}",
        f"[bold]Status:[/bold] [{status_color}]{status_text}[/{status_color}]",
        f"[bold]Installed:[/bold] [{inst_color}]{inst_text}[/{inst_color}]",
        f"[bold]Port:[/bold] {entity.port}",
        f"[bold]Active Model:[/bold] {entity.active_model or 'None'}",
        f"[bold]Models:[/bold] {len(entity.available_models)}",
        dir_line,
    ]
    if default_line:
        lines.append(default_line)
    return lines


# ---------------------------------------------------------------------------
# Model table helpers
# ---------------------------------------------------------------------------

def model_profile_label(run_cfg: ModelRunConfig | None) -> str:
    """Build the 'Run Profile' column text for a model row in the DataTable."""
    if run_cfg and run_cfg.profiles:
        return f"[green]{run_cfg.default_profile}[/green] ({len(run_cfg.profiles)})"
    return "[dim]none[/dim]"
