from __future__ import annotations

import re
import shutil
import socket
import subprocess
import json
import urllib.request
import urllib.error
from pathlib import Path
from typing import Callable

from llm_management.entities import LlmFrameworkEntity, ModelEntity

_DEFAULT_GGUF_DIR = Path("/root/models/gguf")

_LLAMA_SERVER_NAMES = ["llama-server", "llama.cpp/server", "llama-cpp-server"]

_SERVICE_FILE = Path("/etc/systemd/system/llama-cpp.service")


def _iter_model_files(scan_dir: Path):
    """Yield gguf files for the managed model layout.

    Preferred layout:
      <scan_dir>/<model-stem>/<model-filename>.gguf

    Backward-compatible fallback:
      <scan_dir>/*.gguf
      nested *.gguf files under subdirs if present
    """
    if not scan_dir.exists():
        return

    seen: set[Path] = set()

    for entry in sorted(scan_dir.iterdir()):
        if entry.is_dir():
            preferred = entry / f"{entry.name}.gguf"
            if preferred.is_file():
                seen.add(preferred.resolve())
                yield preferred
                continue
            for gguf in sorted(entry.glob("*.gguf")):
                resolved = gguf.resolve()
                if resolved not in seen:
                    seen.add(resolved)
                    yield gguf
        elif entry.is_file() and entry.suffix == ".gguf":
            resolved = entry.resolve()
            if resolved not in seen:
                seen.add(resolved)
                yield entry

    for gguf in sorted(scan_dir.glob("**/*.gguf")):
        resolved = gguf.resolve()
        if resolved not in seen:
            seen.add(resolved)
            yield gguf


def _check_port(host: str, port: int, timeout: float = 1.0) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except Exception:
        return False


class LlamaCppAdapter:
    """Adapter for managing the llama.cpp LLM framework."""

    def is_installed(self) -> bool:
        for name in _LLAMA_SERVER_NAMES:
            if shutil.which(name) is not None:
                return True
        common_paths = [
            Path("/usr/local/bin/llama-server"),
            Path("/usr/bin/llama-server"),
            Path.home() / "llama.cpp" / "server",
            Path.home() / "llama.cpp" / "llama-server",
            Path("/opt/llama.cpp/server"),
        ]
        return any(p.exists() for p in common_paths)

    def _find_binary(self) -> str | None:
        for name in _LLAMA_SERVER_NAMES:
            found = shutil.which(name)
            if found:
                return found
        common_paths = [
            Path("/usr/local/bin/llama-server"),
            Path("/usr/bin/llama-server"),
            Path.home() / "llama.cpp" / "server",
            Path.home() / "llama.cpp" / "llama-server",
            Path("/opt/llama.cpp/server"),
        ]
        for p in common_paths:
            if p.exists():
                return str(p)
        return None

    def is_running(self, port: int) -> bool:
        return _check_port("127.0.0.1", port)

    def get_running_port(self) -> int | None:
        """Detect the port of the currently running llama-server from /proc cmdline."""
        try:
            result = subprocess.run(
                ["pgrep", "-f", "llama-server"],
                capture_output=True, text=True, check=False,
            )
            for pid_str in result.stdout.strip().splitlines():
                pid_str = pid_str.strip()
                if not pid_str:
                    continue
                try:
                    raw = Path(f"/proc/{pid_str}/cmdline").read_bytes()
                    parts = [p.decode(errors="replace") for p in raw.split(b"\x00") if p]
                    for i, part in enumerate(parts):
                        if part in ("--port", "-p") and i + 1 < len(parts):
                            return int(parts[i + 1])
                except Exception:
                    continue
        except Exception:
            pass
        return None

    def get_effective_model_dir(self, entity: LlmFrameworkEntity) -> Path:
        """Return the effective model scan directory."""
        if entity.model_dir:
            return Path(entity.model_dir)
        return _DEFAULT_GGUF_DIR

    def update_service(
        self,
        model_path: str,
        profile: "ModelRunProfile",  # type: ignore[name-defined]  # noqa: F821
        extra_args: list[str],
        port: int,
        host: str = "127.0.0.1",
        restart_service: bool = True,
    ) -> None:
        """
        Rewrite ExecStart in llama-cpp.service with the given model + profile params.
        Optionally restart the service after daemon-reload.
        Preserves existing -t / -b / -ub values from the current service file.
        """
        if not _SERVICE_FILE.exists():
            raise FileNotFoundError(f"Service file not found: {_SERVICE_FILE}")

        content = _SERVICE_FILE.read_text()

        # Preserve threading/batch params from existing ExecStart
        t_val, b_val, ub_val = "12", "1024", "512"
        for line in content.splitlines():
            if line.strip().startswith("ExecStart="):
                parts = line.strip()[len("ExecStart="):].split()
                for i, p in enumerate(parts):
                    if p == "-t" and i + 1 < len(parts):
                        t_val = parts[i + 1]
                    elif p == "-b" and i + 1 < len(parts):
                        b_val = parts[i + 1]
                    elif p in ("-ub", "--ubatch-size") and i + 1 < len(parts):
                        ub_val = parts[i + 1]

        binary = self._find_binary() or "llama-server"
        model_alias = Path(model_path).name  # basename, e.g. "Qwen3.5-35B...gguf"
        cmd_parts = [
            binary,
            "-m", model_path,
            "-a", model_alias,          # alias = basename, so API model field matches
            "--host", host,
            "--port", str(port),
            "-c", str(profile.context_size),
            "-ngl", str(profile.gpu_layers),
            "-t", t_val,
            "-b", b_val,
            "-ub", ub_val,
        ] + extra_args

        new_exec = "ExecStart=" + " ".join(cmd_parts)
        new_lines = [
            new_exec if ln.strip().startswith("ExecStart=") else ln
            for ln in content.splitlines()
        ]
        tmp = _SERVICE_FILE.with_suffix(".service.tmp")
        tmp.write_text("\n".join(new_lines) + "\n")
        tmp.replace(_SERVICE_FILE)

        subprocess.run(["systemctl", "daemon-reload"], capture_output=True, check=False)
        if restart_service:
            subprocess.run(["systemctl", "restart", "llama-cpp.service"], capture_output=True, check=False)

    def _get_service_model_path(self) -> str | None:
        """Extract -m <model_path> from the service file's ExecStart line.

        Returns None if the flag is absent or the service file does not exist.
        """
        return self.get_service_params().get("model_path")

    def get_service_params(self) -> dict:
        """Extract -m, -c, -ngl from the service file's ExecStart line.

        Returns a dict with keys: model_path (str), context_size (int), gpu_layers (int).
        Missing flags are absent from the returned dict.
        """
        if not _SERVICE_FILE.exists():
            return {}
        for line in _SERVICE_FILE.read_text().splitlines():
            if not line.strip().startswith("ExecStart="):
                continue
            parts = line.strip()[len("ExecStart="):].split()
            params: dict = {}
            for i, p in enumerate(parts):
                if p == "-m" and i + 1 < len(parts):
                    params["model_path"] = parts[i + 1]
                elif p == "-c" and i + 1 < len(parts):
                    try:
                        params["context_size"] = int(parts[i + 1])
                    except ValueError:
                        pass
                elif p == "-ngl" and i + 1 < len(parts):
                    try:
                        params["gpu_layers"] = int(parts[i + 1])
                    except ValueError:
                        pass
            return params
        return {}

    def start(self, entity: LlmFrameworkEntity) -> None:
        """Start llama-server via systemctl.

        Enforces two hard preconditions before touching systemd:
          1. Service file must exist.
          2. ExecStart must contain -m <model_path> — bare starts are forbidden.

        After starting, performs a self-check: kills any orphan llama-server
        processes not owned by systemd and raises RuntimeError if any were found
        (the service itself continues running; orphans have been cleaned up).

        Never spawns a bare Popen — systemd is the single source of truth.
        """
        if not _SERVICE_FILE.exists():
            raise FileNotFoundError(
                f"Service file not found: {_SERVICE_FILE}. "
                "Use 'Default (f)' to configure a model and create the service first."
            )
        model_path = self._get_service_model_path()
        if not model_path:
            raise RuntimeError(
                "Bare start forbidden: llama-cpp.service ExecStart has no -m <model_path>. "
                "Use 'Default (f)' in the llama.cpp page to set a model before starting."
            )
        subprocess.run(["systemctl", "start", "llama-cpp.service"],
                       capture_output=True, check=False)
        # Post-start self-check: clean up any orphans and surface the finding.
        orphans_killed = self._kill_orphans()
        if orphans_killed:
            raise RuntimeError(
                f"Post-start self-check: found and killed {orphans_killed} orphan "
                "llama-server process(es). Service is running under systemd; "
                "orphans have been cleaned up."
            )

    def stop(self) -> None:
        """Stop llama-server: systemctl stop (prevents Restart=always re-spawn) + kill orphans."""
        if _SERVICE_FILE.exists():
            subprocess.run(["systemctl", "stop", "llama-cpp.service"],
                           capture_output=True, check=False)
        self._kill_orphans()

    def _kill_orphans(self) -> int:
        """Kill llama-server processes not owned by systemd.

        Returns the number of orphan processes killed.
        """
        killed = 0
        try:
            result = subprocess.run(
                ["pgrep", "-f", "llama-server"],
                capture_output=True, text=True, check=False,
            )
            if result.returncode != 0:
                return 0
            service_pid_str = subprocess.run(
                ["systemctl", "show", "llama-cpp.service", "--property=MainPID", "--value"],
                capture_output=True, text=True, check=False,
            ).stdout.strip()
            service_pid = int(service_pid_str) if service_pid_str.isdigit() else 0
            for pid_str in result.stdout.strip().splitlines():
                pid = int(pid_str)
                if pid != service_pid:
                    subprocess.run(["kill", str(pid)], capture_output=True, check=False)
                    killed += 1
        except Exception:
            pass
        return killed

    def list_models(self, model_dir: Path | None = None) -> list[ModelEntity]:
        """Scan model directory for managed gguf model files."""
        scan_dir = model_dir if model_dir is not None else _DEFAULT_GGUF_DIR
        models: list[ModelEntity] = []
        if not scan_dir.exists():
            return models
        try:
            for gguf_file in _iter_model_files(scan_dir):
                size_bytes: int | None = None
                try:
                    size_bytes = gguf_file.stat().st_size
                except Exception:
                    pass
                models.append(
                    ModelEntity(
                        name=gguf_file.name,
                        size_bytes=size_bytes,
                        framework="llama.cpp",
                        full_path=str(gguf_file),
                    )
                )
        except Exception:
            pass
        return models

    def delete_model(self, name: str, model_dir: Path | None = None) -> None:
        """Delete a model file and its managed folder if it becomes empty."""
        scan_dir = model_dir if model_dir is not None else _DEFAULT_GGUF_DIR
        for gguf_file in _iter_model_files(scan_dir):
            if gguf_file.name == name:
                gguf_file.unlink()
                parent = gguf_file.parent
                if parent != scan_dir and parent.exists():
                    try:
                        next(parent.iterdir())
                    except StopIteration:
                        parent.rmdir()
                return

    def move_models(
        self,
        entity: LlmFrameworkEntity,
        new_dir: str,
        progress_cb: Callable[[str], None] | None = None,
    ) -> None:
        """
        Move all managed .gguf files from current model dir to new_dir:
        1. Copy each file into <new_dir>/<model-stem>/<filename>.gguf.
        2. Delete originals only after all copies succeed.
        Raises on copy error so old files are never deleted prematurely.
        """
        new_path = Path(new_dir)
        new_path.mkdir(parents=True, exist_ok=True)

        current_dir = self.get_effective_model_dir(entity)

        if current_dir == new_path:
            entity.model_dir = str(new_path)
            return

        files_to_move: list[Path] = []
        if current_dir.exists():
            files_to_move = list(_iter_model_files(current_dir))

        total = len(files_to_move)
        successfully_copied: list[Path] = []

        for i, gguf_file in enumerate(files_to_move):
            model_folder = new_path / gguf_file.stem
            model_folder.mkdir(parents=True, exist_ok=True)
            dest = model_folder / gguf_file.name
            if progress_cb:
                progress_cb(f"Copying {i + 1}/{total}: {gguf_file.name}")
            shutil.copy2(str(gguf_file), str(dest))  # raises on error
            successfully_copied.append(gguf_file)

        # All copies succeeded — now delete originals
        for gguf_file in successfully_copied:
            if progress_cb:
                progress_cb(f"Removing old: {gguf_file.name}")
            try:
                gguf_file.unlink()
            except Exception:
                pass
            parent = gguf_file.parent
            if parent != current_dir and parent.exists():
                try:
                    next(parent.iterdir())
                except StopIteration:
                    try:
                        parent.rmdir()
                    except Exception:
                        pass

        entity.model_dir = str(new_path)

    def get_active_model_name(self) -> str | None:
        """Return the model filename currently loaded by the running llama-server."""
        cmd = get_running_llamaserver_cmd()
        if not cmd:
            return None
        for i, part in enumerate(cmd):
            if part == "-m" and i + 1 < len(cmd):
                return Path(cmd[i + 1]).name
        return None

    def refresh(self, entity: LlmFrameworkEntity) -> LlmFrameworkEntity:
        """Update entity with current state, auto-detecting port from running process."""
        entity.is_installed = self.is_installed()
        # Always probe the actual running port — overrides any stale default
        running_port = self.get_running_port()
        if running_port:
            entity.port = running_port
        entity.is_running = self.is_running(entity.port)
        entity.active_model = self.get_active_model_name() if entity.is_running else None
        model_dir = self.get_effective_model_dir(entity)
        entity.available_models = self.list_models(model_dir)
        return entity


class LlamaCpp:
    """Persistent, stateful manager for the local llama.cpp server.

    Wraps LlamaCppAdapter (implementation) and adds:
      - In-memory state: is_running, port, active_model, models (with profiles)
      - refresh() to poll running state and rebuild model list
      - start_model() with single-server enforcement and VRAM check
      - stop() to cleanly shut down the server

    Access model data via: llm_management.llama_cpp.models
    """

    def __init__(self, dir_repo, config_repo) -> None:
        from llm_management.model_dir_repo import ModelDirRepo
        from llm_management.model_run_config_repo import ModelRunConfigRepo

        self._impl = LlamaCppAdapter()
        self._dir_repo: ModelDirRepo = dir_repo
        self._config_repo: ModelRunConfigRepo = config_repo

        # Live state (refreshed periodically)
        self.is_installed: bool = False
        self.is_running: bool = False
        self.port: int = dir_repo.get_port("llama.cpp") or 8080
        self.active_model: str | None = None
        self.model_dir: str | None = dir_repo.get("llama.cpp")
        self.models: list[dict] = []
        # [{model, path, size_bytes, extra_args, profiles: [{name, is_default, settings: {...}}]}]

    # ------------------------------------------------------------------
    # State refresh
    # ------------------------------------------------------------------

    def refresh(self) -> None:
        """Poll running status, detect port, rebuild model list."""
        self.is_installed = self._impl.is_installed()
        running_port = self._impl.get_running_port()
        if running_port:
            self.port = running_port
        self.is_running = _check_port("127.0.0.1", self.port)
        self.active_model = self._impl.get_active_model_name() if self.is_running else None
        # Re-read model_dir from disk (may change via TUI)
        self.model_dir = self._dir_repo.get("llama.cpp")
        self._refresh_models()
        # Persist auto-detected port change
        saved = self._dir_repo.get_port("llama.cpp")
        if self.port != (saved or 8080):
            try:
                self._dir_repo.set_port("llama.cpp", self.port)
            except Exception:
                pass

    def _refresh_models(self) -> None:
        """Rebuild self.models from directory scan + config repo profiles."""
        scan_dir = Path(self.model_dir) if self.model_dir else _DEFAULT_GGUF_DIR
        self.models = []
        if not scan_dir.exists():
            return
        for gguf in _iter_model_files(scan_dir):
            cfg = self._config_repo.get(gguf.name)
            profiles: list[dict] = []
            extra_args: list[str] = []
            if cfg:
                extra_args = cfg.extra_args or []
                for pname, prof in cfg.profiles.items():
                    profiles.append({
                        "name": pname,
                        "is_default": pname == cfg.default_profile,
                        "settings": {
                            "context_size": prof.context_size,
                            "gpu_layers": prof.gpu_layers,
                            "max_tokens": prof.max_tokens,
                            "temp": prof.temp,
                            "top_p": prof.top_p,
                            "top_k": prof.top_k,
                            "min_p": prof.min_p,
                            "repeat_penalty": prof.repeat_penalty,
                        },
                    })
            try:
                size = gguf.stat().st_size
            except Exception:
                size = None
            self.models.append({
                "model": gguf.name,
                "path": str(gguf),
                "size_bytes": size,
                "extra_args": extra_args,
                "profiles": profiles,
            })

    # ------------------------------------------------------------------
    # Lifecycle: start / stop
    # ------------------------------------------------------------------

    def start_model(
        self,
        model_name: str,
        profile_name: str | None = None,
        progress_cb: Callable[[str], None] | None = None,
    ) -> None:
        """Start llama.cpp server with the given model and profile.

        1. Resolve model path and profile from self.models
        2. Check VRAM is free (warn if occupied)
        3. Stop any existing llama-server (single-server enforcement)
        4. Update service file with model + profile params
        5. Start the service
        """
        def _progress(msg: str) -> None:
            if progress_cb:
                progress_cb(msg)

        # Find model in self.models
        model_entry = next((m for m in self.models if m["model"] == model_name), None)
        if model_entry is None:
            raise ValueError(f"Model '{model_name}' not found in {self.model_dir}")
        model_path = model_entry["path"]

        # Resolve profile
        cfg = self._config_repo.get(model_name)
        if cfg is None or not cfg.profiles:
            raise ValueError(f"No run profiles configured for '{model_name}'")
        if profile_name is None:
            profile_name = cfg.default_profile
        profile = cfg.profiles.get(profile_name)
        if profile is None:
            profile = cfg.get_default() or next(iter(cfg.profiles.values()))
            profile_name = profile.name
        extra_args = cfg.extra_args or []

        # VRAM check
        vram = check_vram()
        if vram:
            used_pct = round(vram["used_mb"] / vram["total_mb"] * 100) if vram.get("total_mb") else 0
            _progress(
                f"VRAM: {vram['used_mb']}MB / {vram['total_mb']}MB ({used_pct}%) — "
                f"{vram['free_mb']}MB free"
            )
            if used_pct >= 50:
                _progress(f"WARNING: VRAM {used_pct}% occupied")

        # Single-server enforcement: stop any running llama-server
        if self.is_running:
            _progress("Stopping existing llama.cpp server…")
            self.stop()
            wait_for_vram_clear(progress_cb=progress_cb, timeout=30)

        # Check if already the correct configuration
        current = self._impl.get_service_params()
        already_correct = (
            current.get("model_path") == model_path
            and current.get("context_size") == profile.context_size
            and current.get("gpu_layers") == profile.gpu_layers
        )

        if not already_correct:
            _progress(f"Updating llama.cpp → {model_name} / {profile_name}…")
            self._impl.update_service(
                model_path,
                profile,
                extra_args,
                self.port,
                restart_service=False,
            )
            self._dir_repo.set_default("llama.cpp", model_name, profile_name)
        else:
            _progress(f"llama.cpp already configured for {model_name} / {profile_name}")

        # Start
        _progress("Starting llama.cpp server…")
        entity = self._to_entity()
        self._impl.start(entity)
        self.refresh()
        _progress(f"llama.cpp running on port {self.port}")

    def stop(self) -> None:
        """Stop llama.cpp server and clean up orphans."""
        self._impl.stop()
        self.is_running = False
        self.active_model = None

    def start(self, entity: LlmFrameworkEntity) -> None:
        """Start llama.cpp via the adapter and refresh in-memory state."""
        self._impl.start(entity)
        self.refresh()

    def ensure_single_server(self) -> None:
        """Kill any llama-server processes not owned by systemd."""
        self._impl._kill_orphans()

    # ------------------------------------------------------------------
    # Delegated adapter methods (for backward compat / direct access)
    # ------------------------------------------------------------------

    def update_service(self, model_path, profile, extra_args, port, host="127.0.0.1", restart_service=True):
        return self._impl.update_service(
            model_path,
            profile,
            extra_args,
            port,
            host,
            restart_service=restart_service,
        )

    def get_service_params(self) -> dict:
        return self._impl.get_service_params()

    def list_models(self, model_dir=None):
        return self._impl.list_models(model_dir)

    def delete_model(self, name, model_dir=None):
        return self._impl.delete_model(name, model_dir)

    def move_models(self, entity, new_dir, progress_cb=None):
        return self._impl.move_models(entity, new_dir, progress_cb)

    def get_effective_model_dir(self, entity):
        return self._impl.get_effective_model_dir(entity)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _to_entity(self) -> LlmFrameworkEntity:
        """Build an LlmFrameworkEntity from current state (backward compat)."""
        return LlmFrameworkEntity(
            name="llama.cpp",
            port=self.port,
            is_running=self.is_running,
            is_installed=self.is_installed,
            active_model=self.active_model,
            model_dir=self.model_dir,
        )


# ---------------------------------------------------------------------------
# VRAM / profile test helpers (module-level, no adapter state needed)
# ---------------------------------------------------------------------------

# Fatal: model could not be loaded at all
_OOM_FATAL_PATTERNS = [
    "failed to initialize the context",
    "common_init_result: failed",
    "common_init_from_params: failed",
    "graph_reserve: failed",
]

# Warning: cudaMalloc errors that appear but model continues (layers fall to CPU)
_OOM_WARN_PATTERNS = [
    "cudamalloc failed: out of memory",
    "failed to allocate cuda",
    "ggml_gallocr_reserve_n_impl: failed",
]

# Keep combined for legacy callers
_OOM_PATTERNS = _OOM_FATAL_PATTERNS + _OOM_WARN_PATTERNS


def check_vram() -> dict:
    """
    Query nvidia-smi for current VRAM usage.
    Returns dict with keys used_mb, total_mb, free_mb, or {} if unavailable.
    """
    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=memory.used,memory.total,memory.free",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True, text=True, timeout=5, check=False,
        )
        if result.returncode != 0 or not result.stdout.strip():
            return {}
        parts = result.stdout.strip().splitlines()[0].split(",")
        return {
            "used_mb": int(parts[0].strip()),
            "total_mb": int(parts[1].strip()),
            "free_mb": int(parts[2].strip()),
        }
    except Exception:
        return {}


def wait_for_vram_clear(
    progress_cb: Callable[[str], None] | None = None,
    timeout: int = 30,
    poll_interval: float = 1.0,
    clear_used_mb: int = 2048,
) -> bool:
    """Wait until VRAM is mostly clear enough for a new llama.cpp run."""
    import time as _time

    start = _time.monotonic()
    while _time.monotonic() - start < timeout:
        vram = check_vram()
        if not vram:
            return True
        used = int(vram.get("used_mb", 0))
        total = int(vram.get("total_mb", 0))
        free = int(vram.get("free_mb", 0))
        pct = round(used / total * 100) if total else 0
        if used <= clear_used_mb:
            return True
        if progress_cb:
            progress_cb(
                f"Waiting for VRAM to clear: {used} MB used / {free} MB free ({pct}%)"
            )
        _time.sleep(poll_interval)
    return False


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _parse_perf(output: str) -> tuple[float | None, float | None]:
    """
    Extract (prompt_tps, generation_tps) from llama-cli output.
    Handles two formats:
      1. Bracket summary:  [ Prompt: 203.6 t/s | Generation: 70.8 t/s ]
      2. Verbose perf log: llama_perf_context_print:  prompt eval time = ... (xx.xx tokens per second)
    Returns None for each value if not found.
    """
    prompt_tps: float | None = None
    eval_tps: float | None = None

    # Format 1 — bracket summary line (takes priority, more accurate)
    m = re.search(
        r"\[\s*Prompt:\s*([\d.]+)\s*t/s\s*\|\s*Generation:\s*([\d.]+)\s*t/s",
        output, re.IGNORECASE,
    )
    if m:
        return float(m.group(1)), float(m.group(2))

    # Format 2 — llama_perf_context_print verbose lines
    for line in output.splitlines():
        ll = line.lower()
        m2 = re.search(r"([\d.]+)\s*tokens per second", line, re.IGNORECASE)
        if not m2:
            continue
        if "prompt eval time" in ll:
            prompt_tps = float(m2.group(1))
        elif "eval time" in ll:
            eval_tps = float(m2.group(1))

    return prompt_tps, eval_tps


def get_running_llamaserver_cmd() -> list[str] | None:
    """
    Return the full argv of the currently running llama-server process,
    or None if no llama-server is detected.
    This lets us restart with identical flags (port, model, etc.) after a test.
    """
    try:
        result = subprocess.run(
            ["pgrep", "-f", "llama-server"],
            capture_output=True, text=True, check=False,
        )
        for pid_str in result.stdout.strip().splitlines():
            pid_str = pid_str.strip()
            if not pid_str:
                continue
            try:
                raw = Path(f"/proc/{pid_str}/cmdline").read_bytes()
                parts = [p.decode(errors="replace") for p in raw.split(b"\x00") if p]
                if parts:
                    return parts
            except Exception:
                continue
    except Exception:
        pass
    return None


def _free_vram_before_test(progress_cb: Callable[[str], None] | None = None) -> None:
    """Kill any running llama-cli / llama-server processes to free VRAM before test."""
    targets = ["llama-cli", "llama-server", "llama.cpp/server", "llama-cpp-server"]
    killed = False
    for name in targets:
        result = subprocess.run(
            ["pkill", "-f", name], capture_output=True, check=False
        )
        if result.returncode == 0:
            killed = True
    if killed:
        if progress_cb:
            progress_cb("Killed existing llama processes — waiting 3s for VRAM to free ...")
        import time as _t
        _t.sleep(3)
    wait_for_vram_clear(progress_cb=progress_cb, timeout=30)


def _find_llama_bench() -> str | None:
    return (
        shutil.which("llama-bench")
        or shutil.which("llama-bench-cuda")
        or shutil.which("bench")
    )


def _parse_bench_rows(output: str) -> dict[str, str]:
    rows: dict[str, str] = {}
    for line in output.splitlines():
        if "|" not in line:
            continue
        parts = [part.strip() for part in line.split("|")]
        if len(parts) < 3:
            continue
        test_name = parts[-3]
        score = parts[-2]
        if re.fullmatch(r"(pp|tg)\d+", test_name):
            rows[test_name] = score
    return rows


def benchmark_profile(
    model_path: str,
    profile: "ModelRunProfile",  # type: ignore[name-defined]  # noqa: F821
    progress_cb: Callable[[str], None] | None = None,
    timeout: int = 240,
) -> tuple[bool, str]:
    """Run llama-bench for the given model/profile and return a summary."""
    bench = _find_llama_bench()
    if not bench:
        return False, "BENCH unavailable — llama-bench not found"

    _free_vram_before_test(progress_cb)
    if progress_cb:
        progress_cb(
            f"Running llama-bench  pp=512  tg={min(profile.max_tokens, 128)}  ngl={profile.gpu_layers} ..."
        )

    cmd = [
        bench,
        "-r", "1",
        "-m", model_path,
        "-p", "512",
        "-n", str(min(profile.max_tokens, 128)),
        "-ngl", str(profile.gpu_layers),
    ]
    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except Exception as exc:
        return False, f"BENCH failed to start: {exc}"

    combined = "\n".join([result.stdout.strip(), result.stderr.strip()]).strip()
    rows = _parse_bench_rows(combined)
    if progress_cb and rows:
        for key in ("pp512", "tg128"):
            if key in rows:
                progress_cb(f"bench {key}: {rows[key]}")

    if result.returncode != 0:
        tail = combined.splitlines()[-6:]
        return False, "BENCH failed:\n" + "\n".join(tail)

    parts: list[str] = []
    if "pp512" in rows:
        parts.append(f"pp512 {rows['pp512']}")
    if "tg128" in rows:
        parts.append(f"tg128 {rows['tg128']}")
    if not parts:
        tail = combined.splitlines()[-6:]
        return True, "BENCH completed, but no pp512/tg128 rows were parsed:\n" + "\n".join(tail)
    return True, "BENCH — " + "  |  ".join(parts)


def tool_call_profile_test(
    model_path: str,
    profile: "ModelRunProfile",  # type: ignore[name-defined]  # noqa: F821
    extra_args: list[str] | None = None,
    progress_cb: Callable[[str], None] | None = None,
    timeout: int = 120,
) -> tuple[bool, str]:
    """Start a temporary llama-server and verify OpenAI-compatible tool calling."""
    import time as _time

    server = (
        shutil.which("llama-server")
        or shutil.which("llama.cpp/server")
        or shutil.which("llama-cpp-server")
    )
    if not server:
        return False, "TOOL CALL unavailable — llama-server not found"

    _free_vram_before_test(progress_cb)
    port = _find_free_port()
    extra_flags = list(extra_args or [])
    model_alias = Path(model_path).name
    cmd = [
        server,
        "-m", model_path,
        "-a", model_alias,
        "--host", "127.0.0.1",
        "--port", str(port),
        "-c", str(profile.context_size),
        "-ngl", str(profile.gpu_layers),
        "-n", "256",
    ] + extra_flags

    if progress_cb:
        progress_cb(f"Starting temporary llama-server for tool call test on :{port} ...")

    try:
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
    except Exception as exc:
        return False, f"TOOL CALL failed to start server: {exc}"

    stderr_lines: list[str] = []

    def _poll_ready() -> bool:
        deadline = _time.monotonic() + timeout
        while _time.monotonic() < deadline:
            if proc.poll() is not None:
                return False
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as resp:
                    if resp.status == 200:
                        return True
            except Exception:
                pass
            _time.sleep(1)
        return False

    try:
        if not _poll_ready():
            try:
                if proc.stderr is not None:
                    stderr_lines = [line.rstrip() for line in proc.stderr.readlines()[-8:]]
            except Exception:
                pass
            return False, "TOOL CALL server did not become ready:\n" + "\n".join(stderr_lines[-6:])

        if progress_cb:
            progress_cb("Sending tool call request ...")

        payload = {
            "model": model_alias,
            "messages": [
                {
                    "role": "user",
                    "content": "Use the available tool to add 2 and 3. Do not answer directly.",
                }
            ],
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "add_numbers",
                        "description": "Add two integers.",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "a": {"type": "integer"},
                                "b": {"type": "integer"},
                            },
                            "required": ["a", "b"],
                        },
                    },
                }
            ],
            "tool_choice": "auto",
        }
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            body = json.loads(resp.read().decode("utf-8"))

        tool_calls = (
            body.get("choices", [{}])[0]
            .get("message", {})
            .get("tool_calls", [])
        )
        if not tool_calls:
            return False, "TOOL CALL failed — no tool_calls in response"

        fn = tool_calls[0].get("function", {})
        name = fn.get("name", "?")
        args = fn.get("arguments", "")
        if progress_cb:
            progress_cb(f"tool_call {name}: {args}")
        return True, f"TOOL CALL — {name}({args})"

    except urllib.error.HTTPError as exc:
        try:
            detail = exc.read().decode("utf-8")
        except Exception:
            detail = str(exc)
        return False, f"TOOL CALL HTTP {exc.code}: {detail}"
    except Exception as exc:
        return False, f"TOOL CALL failed: {exc}"
    finally:
        try:
            proc.kill()
        except Exception:
            pass
        try:
            proc.wait(timeout=5)
        except Exception:
            pass
        wait_for_vram_clear(progress_cb=progress_cb, timeout=30)


def test_profile_load(
    model_path: str,
    profile: "ModelRunProfile",  # type: ignore[name-defined]  # noqa: F821
    extra_args: list[str] | None = None,
    progress_cb: Callable[[str], None] | None = None,
    on_proc: Callable | None = None,
    timeout: int = 180,
) -> tuple[bool, str]:
    """
    Load the model with the profile's settings and a short prompt, then detect:
      - CLEAN: no OOM messages at all  (ideal)
      - WARN:  cudaMalloc warnings but model loaded  (some layers fell to CPU)
      - FAIL:  model could not initialize at all
    Streams llama-cli stderr in real time so the user can watch progress.
    Returns (success, message); success=False only on hard FAIL.
    """
    import threading as _th
    import time as _time

    # 1. Kill existing llama processes and free VRAM
    _free_vram_before_test(progress_cb)

    # 2. Check VRAM state after freeing
    vram = check_vram()
    if vram:
        used, total, free = vram["used_mb"], vram["total_mb"], vram["free_mb"]
        pct = round(used / total * 100) if total else 0
        if progress_cb:
            progress_cb(
                f"VRAM: {used} MB / {total} MB used ({pct}%)  —  {free} MB free"
            )
        if pct >= 50 and progress_cb:
            progress_cb(
                f"WARNING: VRAM still {pct}% occupied — results may be affected"
            )
    else:
        if progress_cb:
            progress_cb("nvidia-smi unavailable — cannot verify VRAM state")

    # 3. Find llama-cli binary
    llama_cli = (
        shutil.which("llama-cli")
        or shutil.which("llama-cli-cuda")
        or shutil.which("main")
    )
    if not llama_cli:
        return False, "llama-cli not found in PATH"

    # Cap at 256 so thinking models (e.g. GLM) can finish their <think> phase
    # and produce the stats line; small enough to keep the test fast.
    test_n = min(profile.max_tokens, 256)
    extra_flags = list(extra_args or [])

    cmd = [
        llama_cli,
        "-m", model_path,
        "-c", str(profile.context_size),
        "-ngl", str(profile.gpu_layers),
        "--temp", str(profile.temp),
        "--top-p", str(profile.top_p),
        "--repeat-penalty", str(profile.repeat_penalty),
        "-n", str(test_n),
        "-p", "Hi",
        "--single-turn",
        "--simple-io",
    ] + extra_flags

    if progress_cb:
        progress_cb(
            f"Loading  ctx={profile.context_size}  ngl={profile.gpu_layers}  "
            f"n={test_n} ..."
        )

    try:
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
    except Exception as exc:
        return False, f"Failed to start llama-cli: {exc}"

    if on_proc is not None:
        on_proc(proc)

    # Collect output for analysis; stream stderr live
    stderr_lines: list[str] = []
    stdout_lines: list[str] = []
    _last_line_ts: list[float] = [_time.monotonic()]

    def _read_stderr() -> None:
        for raw in proc.stderr:
            try:
                line = raw.rstrip()
                if line:
                    stderr_lines.append(line)
                    _last_line_ts[0] = _time.monotonic()
                    if progress_cb:
                        display = line if len(line) <= 110 else line[:107] + "..."
                        try:
                            progress_cb(display)
                        except Exception:
                            pass
            except Exception:
                pass

    def _read_stdout() -> None:
        # Collect all stdout silently — model thinking/response text is not
        # useful progress and calling progress_cb for every line slows the
        # thread enough that the 5s join timeout expires before the stats line
        # (which arrives at the very end) is appended.
        # Only surface the stats summary line so the user sees it live.
        for raw in proc.stdout:
            try:
                line = raw.rstrip()
                if line:
                    stdout_lines.append(line)
                    _last_line_ts[0] = _time.monotonic()
                    if progress_cb and re.search(r"\[\s*Prompt:", line):
                        try:
                            progress_cb(line)
                        except Exception:
                            pass
            except Exception:
                pass

    def _ticker() -> None:
        start = _time.monotonic()
        while proc.poll() is None:
            _time.sleep(1)
            if proc.poll() is not None:
                break
            elapsed = _time.monotonic() - start
            if _time.monotonic() - _last_line_ts[0] > 3.0 and progress_cb:
                progress_cb(f"Loading ... {elapsed:.0f}s  (k = stop)")

    t_err = _th.Thread(target=_read_stderr, daemon=True)
    t_out = _th.Thread(target=_read_stdout, daemon=True)
    t_tick = _th.Thread(target=_ticker, daemon=True)
    t_err.start()
    t_out.start()
    t_tick.start()

    try:
        proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()
        t_err.join(timeout=3)
        t_out.join(timeout=3)
        return True, (
            f"Timed out after {timeout}s — model may still be loading. "
            f"ctx={profile.context_size}  ngl={profile.gpu_layers}"
        )

    # Process has exited — pipe write-end is closed, readers finish on EOF.
    # No timeout needed; they complete in milliseconds.
    t_err.join()
    t_out.join()

    combined_raw = "\n".join(stderr_lines + stdout_lines)
    combined_low = combined_raw.lower()

    # Check for hard failure (model could not initialize)
    fatal_lines = [
        l for l in combined_raw.splitlines()
        if any(p in l.lower() for p in _OOM_FATAL_PATTERNS)
    ]
    if fatal_lines:
        return False, (
            "FAIL — model could not load (OOM):\n" + "\n".join(fatal_lines[:6])
        )

    if proc.returncode not in (0, None):
        tail = combined_raw.strip().splitlines()[-5:]
        return False, f"Process exited {proc.returncode}:\n" + "\n".join(tail)

    # Check for OOM warnings (model loaded but with VRAM pressure)
    warn_lines = [
        l for l in combined_raw.splitlines()
        if any(p in l.lower() for p in _OOM_WARN_PATTERNS)
    ]

    # Parse t/s
    prompt_tps, eval_tps = _parse_perf(combined_raw)
    perf_parts: list[str] = []
    if prompt_tps is not None:
        perf_parts.append(f"prefill {prompt_tps:.1f} t/s")
    if eval_tps is not None:
        perf_parts.append(f"generation {eval_tps:.1f} t/s")
    perf_str = "  |  " + " / ".join(perf_parts) if perf_parts else ""

    if warn_lines:
        return True, (
            f"WARN — loaded with OOM warnings (some layers may have fallen to CPU):\n"
            + "\n".join(warn_lines[:4])
            + f"\nctx={profile.context_size}  ngl={profile.gpu_layers}{perf_str}"
        )

    return True, f"CLEAN — no OOM  ctx={profile.context_size}  ngl={profile.gpu_layers}{perf_str}"
