from __future__ import annotations

import re
import subprocess
import threading
from pathlib import Path
from typing import TYPE_CHECKING

from llm_management.hub import LlmFrameworkHub
from llm_management.model_run_config_repo import ModelRunConfigRepo
from llm_management.model_dir_repo import ModelDirRepo
from system.action_result import ActionResult

if TYPE_CHECKING:
    from llm_management.entities import ModelEntity, ModelInstanceEntity, ModelRunProfile


class LlmManagement:
    """Public API facade for the LLM management module.

    Holds persistent, stateful instances for each framework:
      - self.llama_cpp: LlamaCpp  — local llama.cpp server management
      - self.ollama: Ollama       — local Ollama server management

    Also keeps self.hub for backward compat with TUI code.
    """

    def __init__(self) -> None:
        self._dir_repo = ModelDirRepo()
        self.run_config_repo = ModelRunConfigRepo()
        self.hub = LlmFrameworkHub()  # backward compat for TUI
        self._prev_running: dict[str, bool] = {}

        # Persistent stateful instances
        from llm_management.llama_cpp import LlamaCpp
        from llm_management.ollama import Ollama
        self.llama_cpp = LlamaCpp(dir_repo=self._dir_repo, config_repo=self.run_config_repo)
        self.ollama = Ollama(dir_repo=self._dir_repo)

    # ------------------------------------------------------------------
    # Refresh (new API — used by daemon)
    # ------------------------------------------------------------------

    def refresh_all(self) -> None:
        """Refresh all framework states (called periodically by daemon)."""
        self.llama_cpp.refresh()
        self.ollama.refresh()

    def run_daemon(self) -> dict:
        """Run one LLM daemon cycle and return serialized state."""
        self.refresh_all()
        auto_stopped = self._enforce_exclusivity_after_refresh()
        lc = self.llama_cpp
        ol = self.ollama
        return {
            "state": [
                {
                    "name": "llama.cpp",
                    "running": lc.is_running,
                    "installed": lc.is_installed,
                    "port": lc.port,
                    "active_model": lc.active_model,
                    "models": [m["model"] for m in lc.models],
                },
                {
                    "name": "ollama",
                    "running": ol.is_running,
                    "installed": ol.is_installed,
                    "port": ol.port,
                    "active_model": None,
                    "models": [m["model"] for m in ol.models],
                },
            ],
            "auto_stopped": auto_stopped,
        }

    # ------------------------------------------------------------------
    # VRAM check (callable by any module)
    # ------------------------------------------------------------------

    @staticmethod
    def check_vram() -> dict:
        """Query nvidia-smi for VRAM usage.

        Returns dict with used_mb, total_mb, free_mb, or {} if unavailable.
        """
        from llm_management.llama_cpp import check_vram
        return check_vram()

    # ------------------------------------------------------------------
    # Convenience properties (backward compat)
    # ------------------------------------------------------------------

    @property
    def llamacpp(self):
        return self.hub.get("llama.cpp")

    @property
    def models(self) -> dict:
        result = {}
        for entity in self.hub.list_all():
            for model in entity.available_models:
                result[model.name] = model
        return result

    # ------------------------------------------------------------------
    # Public API for other modules
    # ------------------------------------------------------------------

    def get_default_run_params(self, model_name: str) -> dict:
        """Return the model's default run profile as a plain params dict, or {}."""
        try:
            cfg = self.run_config_repo.get(model_name)
            default = cfg.get_default() if cfg else None
            if default:
                return {
                    "temperature": default.temp,
                    "maxTokens": default.max_tokens,
                    "topP": default.top_p,
                    "topK": default.top_k,
                    "minP": default.min_p,
                    "repeatPenalty": default.repeat_penalty,
                    "contextSize": default.context_size,
                }
        except Exception:
            pass
        return {}

    def get_model_instance(self, framework_name: str, model_name: str):
        """Return a concrete model instance with runtime/config metadata."""
        framework = self.hub.get(framework_name)
        if framework is None:
            raise ValueError(f"Framework '{framework_name}' unavailable")
        model = self._find_model(framework_name, model_name)
        if model is None:
            raise ValueError(f"Model '{model_name}' not found")

        from llm_management.entities import ModelInstanceEntity

        cfg = self.run_config_repo.get(model.name)
        return ModelInstanceEntity(
            name=model.name,
            framework=framework_name,
            full_path=model.full_path,
            size_bytes=model.size_bytes,
            is_active=framework.active_model == model.name,
            default_profile=cfg.default_profile if cfg and cfg.profiles else None,
            profile_count=len(cfg.profiles) if cfg else 0,
            extra_args=list(cfg.extra_args) if cfg and cfg.extra_args else [],
        )

    def _resolve_llamacpp_model_path(self, model_name: str) -> str:
        model = self._find_model("llama.cpp", model_name)
        if model is None or not model.full_path:
            raise FileNotFoundError(f"Model file not found for '{model_name}'")
        return model.full_path

    def set_llamacpp_default(
        self,
        model_path: str,
        model_name: str,
        profile: ModelRunProfile,
        extra_args: list[str],
        port: int,
    ) -> None:
        """Persist and apply the llama.cpp default target."""
        self._apply_llamacpp_target(
            model_path,
            model_name,
            profile,
            extra_args,
            port,
            persist_default=True,
        )

    def prepare_server_for_spec(self, spec, progress_cb=None) -> str | None:
        """Ensure llama.cpp is running the model + profile required by a cognitive unit spec.

        Uses self.llama_cpp (persistent instance) to check params and update service.
        Returns the local model name for llama.cpp-backed specs, or None otherwise.
        """
        def _progress(msg: str) -> None:
            if progress_cb:
                progress_cb(msg)

        model_str = spec.model
        if not model_str:
            return None
        if "/" in model_str:
            framework_prefix, model_name = model_str.split("/", 1)
            # Keep accepting the legacy "llamalocal/<model>" form during migration.
            if framework_prefix not in {"llamalocal", "llama.cpp"}:
                return None
        else:
            model_name = model_str

        cfg = self.run_config_repo.get(model_name)
        if cfg is None or not cfg.profiles:
            raise ValueError(
                f"No run profiles configured for '{model_name}'. "
                "Add a profile in LLM Management first."
            )
        profile_name = spec.model_profile or cfg.default_profile
        profile = cfg.profiles.get(profile_name)
        if profile is None:
            profile_name = cfg.default_profile
            profile = cfg.profiles.get(profile_name) or next(iter(cfg.profiles.values()))
            profile_name = profile.name
            _progress(f"Profile '{spec.model_profile}' not found — using '{profile_name}'")

        extra_args = cfg.extra_args or []

        port = self.llama_cpp.port

        desired_model_path = self._resolve_llamacpp_model_path(model_name)
        if not Path(desired_model_path).is_file():
            raise FileNotFoundError(f"Model file not found: {desired_model_path}")

        current = self.llama_cpp.get_service_params()

        already_correct = (
            current.get("model_path") == desired_model_path
            and current.get("context_size") == profile.context_size
            and current.get("gpu_layers") == profile.gpu_layers
        )

        if already_correct:
            _progress(f"llama.cpp already running {model_name} / {profile_name}")
        else:
            _progress(f"Updating llama.cpp → {model_name} / {profile_name} …")
            self._apply_llamacpp_target(
                desired_model_path,
                model_name,
                profile,
                extra_args,
                port,
                persist_default=True,
                progress_cb=_progress,
            )
            _progress("llama.cpp restarted.")

        return model_name

    def restore_server_default(self) -> bool:
        """Restore llama.cpp to the configured default model + profile."""
        default = self._dir_repo.get_default("llama.cpp")
        model_name = default.get("model")
        profile_name = default.get("profile")
        if not model_name or not profile_name:
            return False

        cfg = self.run_config_repo.get(model_name)
        if cfg is None:
            return False
        profile = cfg.profiles.get(profile_name) or cfg.profiles.get(cfg.default_profile)
        if profile is None:
            return False

        port = self.llama_cpp.port
        if not port:
            return False

        desired_path = self._resolve_llamacpp_model_path(model_name)
        if not Path(desired_path).is_file():
            return False

        current = self.llama_cpp.get_service_params()
        if current.get("model_path") == desired_path:
            return False

        extra_args = cfg.extra_args or []
        self._apply_llamacpp_target(
            desired_path,
            model_name,
            profile,
            extra_args,
            port,
            persist_default=False,
        )
        return True

    def get_summary(self) -> dict:
        try:
            self.hub.refresh_all()
            frameworks = self.hub.list_all()
            running_count = sum(1 for fw in frameworks if fw.is_running)
            active = next((fw.name for fw in frameworks if fw.is_running), "none")
            items = []
            for fw in frameworks:
                status = "running" if fw.is_running else "stopped"
                items.append(
                    f"{fw.name}: {status} | port {fw.port} | models {len(fw.available_models)}"
                )
                if fw.active_model:
                    items.append(f"active: {fw.active_model}")
            default = self._dir_repo.get_default("llama.cpp")
            if default.get("model"):
                items.append(
                    f"default llama.cpp: {default.get('model')} / {default.get('profile', '-')}"
                )
            return {
                "title": "LLM",
                "running_count": running_count,
                "active_framework": active,
                "frameworks": frameworks,
                "items": items or ["no framework data"],
            }
        except Exception as exc:
            return {
                "title": "LLM",
                "running_count": 0,
                "active_framework": "error",
                "items": [f"error: {exc}"],
            }

    def get_host_summary(self) -> dict:
        cpu_model = self._read_cpu_model()
        cpu_freq = self._read_cpu_freq()
        cpu_temp = self._read_cpu_temp()
        mem = self._read_memory_usage()
        gpus = self._read_gpu_status()

        items = [
            f"cpu: {cpu_model}",
            f"cpu freq: {cpu_freq}",
            f"cpu temp: {cpu_temp}",
            f"memory: {mem}",
        ]
        if gpus:
            items.append("")
            items.append("gpus:")
            for gpu in gpus:
                items.append(
                    f"gpu{gpu['index']}: {gpu['name']}"
                )
                items.append(
                    f"load {gpu['utilization']} | temp {gpu['temperature']} | vram {gpu['memory_used']} / {gpu['memory_total']} ({gpu['memory_percent']})"
                )
        else:
            items.append("")
            items.append("gpus: not available")

        return {
            "title": "System",
            "cpu_model": cpu_model,
            "cpu_freq": cpu_freq,
            "cpu_temp": cpu_temp,
            "memory": mem,
            "gpus": gpus,
            "items": items,
        }

    def run_action(self, action: str, args: dict | None = None) -> ActionResult:
        args = args or {}
        try:
            if action == "get_dashboard":
                self.hub.refresh_all()
                return ActionResult.success(data={
                    "frameworks": self.hub.list_all(),
                    "host_summary": self.get_host_summary(),
                    "all_run_configs": self.run_config_repo.load_all(),
                    "llamacpp_default": self._dir_repo.get_default("llama.cpp"),
                })

            if action == "get_framework":
                self.hub.refresh_all()
                framework = self.hub.get(args["framework_name"])
                if framework is None:
                    return ActionResult.failure(f"Unknown framework: {args['framework_name']}")
                return ActionResult.success(data={
                    "framework": framework,
                    "all_run_configs": self.run_config_repo.load_all(),
                    "llamacpp_default": self._dir_repo.get_default("llama.cpp"),
                })

            if action == "start_framework":
                entity = self._start_framework(args["framework_name"])
                return ActionResult.success(f"Starting {entity.name}...", {"framework": entity})

            if action == "stop_framework":
                entity = self.hub.stop(args["framework_name"])
                return ActionResult.success(f"Stopped {entity.name}", {"framework": entity})

            if action == "refresh_frameworks":
                self.hub.refresh_all()
                return ActionResult.success("Refreshed", {"frameworks": self.hub.list_all()})

            if action == "pull_model":
                framework_name = args["framework_name"]
                model_name = args["model_name"]
                if framework_name != "ollama":
                    return ActionResult.failure("Pull is only supported for ollama")
                from llm_management.ollama import OllamaAdapter
                OllamaAdapter().pull_model(model_name)
                self.hub.refresh_all()
                return ActionResult.success(f"Pulled {model_name}")

            if action == "delete_model":
                self.hub.delete_model(args["framework_name"], args["model_name"])
                return ActionResult.success(f"Deleted {args['model_name']}")

            if action == "change_port":
                framework = self.hub.get(args["framework_name"])
                if framework is None:
                    return ActionResult.failure(f"Unknown framework: {args['framework_name']}")
                new_port = int(args["port"])
                framework.set_port(new_port)
                self._dir_repo.set_port(framework.name, new_port)
                return ActionResult.success(f"Port changed to {new_port}", {"framework": framework})

            if action == "set_model_dir":
                self.hub.set_model_dir(
                    args["framework_name"],
                    args["new_dir"],
                    move_existing=bool(args.get("move_existing", True)),
                    progress_cb=args.get("progress_cb"),
                )
                self.hub.refresh_all()
                action_name = "Moved" if args.get("move_existing", True) else "Set"
                return ActionResult.success(f"{action_name} model dir -> {args['new_dir']}")

            if action == "purge_dir":
                count = self.hub.purge_dir(args["framework_name"], args["dir_path"])
                self.hub.refresh_all()
                return ActionResult.success(
                    f"Purged {count} item(s) from {args['dir_path']}",
                    {"count": count},
                )

            if action == "set_llamacpp_default":
                framework = self.hub.get("llama.cpp")
                if framework is None:
                    return ActionResult.failure("llama.cpp framework unavailable")
                model = self._find_model("llama.cpp", args["model_name"])
                if model is None:
                    return ActionResult.failure(f"Model '{args['model_name']}' not found")
                cfg = self.run_config_repo.get(model.name)
                if not cfg or not cfg.profiles:
                    return ActionResult.failure("No profiles configured for this model. Add a profile first.")
                profile_name = cfg.default_profile
                profile = cfg.profiles.get(profile_name) or next(iter(cfg.profiles.values()))
                model_path = model.full_path or self._resolve_llamacpp_model_path(model.name)
                self.set_llamacpp_default(model_path, model.name, profile, cfg.extra_args or [], framework.port)
                self.hub.refresh_all()
                return ActionResult.success(
                    f"Default set: {model.name} / {profile.name}. Service restarted.",
                    {"model_name": model.name, "profile_name": profile.name},
                )

            if action == "list_model_profiles":
                cfg = self.run_config_repo.get(args["model_name"])
                return ActionResult.success(data={"config": cfg})

            if action == "get_model_instance":
                instance = self.get_model_instance(args["framework_name"], args["model_name"])
                cfg = self.run_config_repo.get(args["model_name"])
                return ActionResult.success(data={"instance": instance, "config": cfg})

            if action == "save_model_profile":
                from llm_management.entities import ModelRunProfile
                payload = args["profile"]
                profile = ModelRunProfile(
                    name=payload["name"],
                    context_size=int(payload["context_size"]),
                    max_tokens=int(payload["max_tokens"]),
                    gpu_layers=int(payload["gpu_layers"]),
                    temp=float(payload["temp"]),
                    top_p=float(payload["top_p"]),
                    top_k=int(payload["top_k"]),
                    min_p=float(payload["min_p"]),
                    repeat_penalty=float(payload["repeat_penalty"]),
                )
                old_name = args.get("old_name")
                if old_name and old_name != profile.name:
                    self.run_config_repo.delete_profile(args["model_name"], old_name)
                self.run_config_repo.upsert_profile(args["model_name"], profile)
                cfg = self.run_config_repo.get(args["model_name"])
                if cfg and cfg.default_profile == profile.name and args.get("auto_restart_if_default"):
                    self._restart_default_profile_if_selected(args["model_name"], profile.name, args.get("model_path"))
                return ActionResult.success(
                    f"Profile '{profile.name}' saved",
                    {"config": self.run_config_repo.get(args["model_name"])},
                )

            if action == "delete_model_profile":
                self.run_config_repo.delete_profile(args["model_name"], args["profile_name"])
                return ActionResult.success(
                    f"Deleted profile '{args['profile_name']}'",
                    {"config": self.run_config_repo.get(args["model_name"])},
                )

            if action == "set_default_model_profile":
                self.run_config_repo.set_default_profile(args["model_name"], args["profile_name"])
                if args.get("auto_restart_if_default"):
                    self._restart_default_profile_if_selected(args["model_name"], args["profile_name"], args.get("model_path"))
                return ActionResult.success(
                    f"Active profile set to '{args['profile_name']}'",
                    {"config": self.run_config_repo.get(args["model_name"])},
                )

            if action == "set_model_extra_args":
                self.run_config_repo.set_extra_args(args["model_name"], args.get("extra_args") or [])
                return ActionResult.success(
                    "Extra args saved",
                    {"config": self.run_config_repo.get(args["model_name"])},
                )

            if action == "test_model_profile":
                return self._test_model_profile(args)

            return ActionResult.failure(f"Unsupported llm action: {action}")
        except Exception as exc:
            return ActionResult.failure(str(exc))

    def run_interactive(self) -> None:
        print("llm interactive mode")
        print("commands: list | start <framework> | stop <framework> | set-default <model> | exit")
        while True:
            raw = input("llm> ").strip()
            if raw in {"exit", "quit", "q"}:
                return
            if raw == "list":
                result = self.run_action("get_dashboard")
                if result.ok:
                    print([(fw.name, fw.is_running, len(fw.available_models)) for fw in result.data["frameworks"]])
                else:
                    print(result.error)
                continue
            parts = raw.split()
            if len(parts) == 2 and parts[0] == "start":
                result = self.run_action("start_framework", {"framework_name": parts[1]})
            elif len(parts) == 2 and parts[0] == "stop":
                result = self.run_action("stop_framework", {"framework_name": parts[1]})
            elif len(parts) == 2 and parts[0] == "set-default":
                result = self.run_action("set_llamacpp_default", {"model_name": parts[1]})
            else:
                print("unknown command")
                continue
            print(result.message if result.ok else result.error)

    def _find_model(self, framework_name: str, model_name: str):
        self.hub.refresh_all()
        framework = self.hub.get(framework_name)
        if framework is None:
            return None
        for model in framework.available_models:
            if model.name == model_name:
                return model
        return None

    def _get_llamacpp_default_target(self) -> dict | None:
        saved = self._dir_repo.get_default("llama.cpp")
        model_name = saved.get("model")
        profile_name = saved.get("profile")
        if not model_name or not profile_name:
            return None
        cfg = self.run_config_repo.get(model_name)
        if cfg is None:
            return None
        profile = cfg.profiles.get(profile_name) or cfg.profiles.get(cfg.default_profile)
        if profile is None:
            return None
        return {
            "model_path": self._resolve_llamacpp_model_path(model_name),
            "model_name": model_name,
            "profile": profile,
            "extra_args": cfg.extra_args or [],
            "port": self.llama_cpp.port,
        }

    def _apply_llamacpp_target(
        self,
        model_path: str,
        model_name: str,
        profile: ModelRunProfile,
        extra_args: list[str],
        port: int,
        *,
        persist_default: bool,
        progress_cb=None,
    ) -> None:
        from llm_management.llama_cpp import wait_for_vram_clear

        def _progress(message: str) -> None:
            if progress_cb:
                progress_cb(message)

        self.hub.refresh_all()
        for other_name, other_entity in self.hub.entities.items():
            if other_name != "llama.cpp" and other_entity.is_running:
                _progress(f"Stopping {other_name} before starting llama.cpp ...")
                self.hub.stop(other_name)

        _progress("Stopping existing llama.cpp server ...")
        self.llama_cpp.stop()

        _progress("Waiting for VRAM to clear ...")
        wait_for_vram_clear(progress_cb=progress_cb, timeout=30)

        _progress(f"Applying llama.cpp target: {model_name} / {profile.name}")
        self.llama_cpp.update_service(
            model_path,
            profile,
            extra_args,
            port,
            restart_service=False,
        )
        if persist_default:
            self._dir_repo.set_default("llama.cpp", model_name, profile.name)

        _progress("Starting llama.cpp server ...")
        entity = self.hub.get("llama.cpp")
        if entity is None:
            raise ValueError("llama.cpp framework unavailable")
        self.llama_cpp.start(entity)
        self.hub.refresh_all()

    def _start_framework(self, framework_name: str):
        self.hub.refresh_all()
        for other_name, other_entity in self.hub.entities.items():
            if other_name != framework_name and other_entity.is_running:
                self.hub.stop(other_name)
        if framework_name == "llama.cpp":
            target = self._get_llamacpp_default_target()
            if target is None:
                raise ValueError("No default llama.cpp model/profile configured")
            self._apply_llamacpp_target(
                target["model_path"],
                target["model_name"],
                target["profile"],
                target["extra_args"],
                target["port"],
                persist_default=False,
            )
            entity = self.hub.get(framework_name)
        else:
            entity = self.hub.start(framework_name)
        self.hub.refresh_all()
        self._prev_running = {
            name: fw.is_running for name, fw in self.hub.entities.items()
        }
        return entity

    def _enforce_exclusivity_after_refresh(self) -> list[str]:
        """Stop the conflicting framework when one framework newly starts."""
        newly_started = [
            name for name, entity in self.hub.entities.items()
            if entity.is_running and not self._prev_running.get(name, False)
        ]
        stopped: list[str] = []
        if newly_started:
            trigger = newly_started[0]
            for name, entity in self.hub.entities.items():
                if name == trigger or not entity.is_running:
                    continue
                self.hub.stop(name)
                stopped.append(name)
        self.hub.refresh_all()
        self._prev_running = {
            name: entity.is_running for name, entity in self.hub.entities.items()
        }
        return stopped

    @staticmethod
    def _read_cpu_model() -> str:
        try:
            for line in Path("/proc/cpuinfo").read_text().splitlines():
                if line.lower().startswith("model name"):
                    return line.split(":", 1)[1].strip()
        except Exception:
            pass
        return "unknown"

    @staticmethod
    def _read_cpu_freq() -> str:
        try:
            values = []
            for line in Path("/proc/cpuinfo").read_text().splitlines():
                if line.lower().startswith("cpu mhz"):
                    values.append(float(line.split(":", 1)[1].strip()))
            if values:
                avg = sum(values) / len(values)
                return f"{avg / 1000:.2f} GHz"
        except Exception:
            pass
        return "N/A"

    @staticmethod
    def _read_cpu_temp() -> str:
        try:
            thermal_root = Path("/sys/class/thermal")
            temps = []
            if thermal_root.exists():
                for entry in thermal_root.glob("thermal_zone*/temp"):
                    try:
                        raw = entry.read_text().strip()
                        value = int(raw)
                        if value > 0:
                            temps.append(value / 1000)
                    except Exception:
                        continue
            if temps:
                return f"{max(temps):.1f} C"
        except Exception:
            pass
        return "N/A"

    @staticmethod
    def _read_memory_usage() -> str:
        try:
            mem_total = None
            mem_available = None
            for line in Path("/proc/meminfo").read_text().splitlines():
                if line.startswith("MemTotal:"):
                    mem_total = int(re.findall(r"\d+", line)[0])
                elif line.startswith("MemAvailable:"):
                    mem_available = int(re.findall(r"\d+", line)[0])
            if mem_total and mem_available is not None:
                used = mem_total - mem_available
                return f"{used / 1024 / 1024:.1f} / {mem_total / 1024 / 1024:.1f} GB"
        except Exception:
            pass
        return "N/A"

    @staticmethod
    def _read_gpu_status() -> list[dict]:
        try:
            result = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=index,name,utilization.gpu,temperature.gpu,memory.used,memory.total",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                check=False,
                timeout=3,
            )
            if result.returncode != 0:
                return []
            gpus = []
            for line in result.stdout.strip().splitlines():
                parts = [part.strip() for part in line.split(",")]
                if len(parts) != 6:
                    continue
                gpus.append({
                    "index": parts[0],
                    "name": parts[1],
                    "utilization": f"{parts[2]}%",
                    "temperature": f"{parts[3]} C",
                    "memory_used": f"{parts[4]} MiB",
                    "memory_total": f"{parts[5]} MiB",
                    "memory_percent": (
                        f"{(float(parts[4]) / float(parts[5]) * 100):.1f}%"
                        if float(parts[5]) > 0 else "0.0%"
                    ),
                })
            return gpus
        except Exception:
            return []

    def _restart_default_profile_if_selected(self, model_name: str, profile_name: str, model_path: str | None) -> None:
        if not model_path:
            return
        saved = self._dir_repo.get_default("llama.cpp")
        if not saved or saved.get("model") != model_name:
            return
        cfg = self.run_config_repo.get(model_name)
        if not cfg:
            return
        profile = cfg.profiles.get(profile_name)
        if profile is None:
            return
        port = self.llama_cpp.port
        extra_args = cfg.extra_args or []
        self._apply_llamacpp_target(
            model_path,
            model_name,
            profile,
            extra_args,
            port,
            persist_default=True,
        )

    def _test_model_profile(self, args: dict) -> ActionResult:
        model_path = args.get("model_path")
        if not model_path:
            return ActionResult.failure("No model path available")
        model_name = args["model_name"]
        profile_name = args["profile_name"]
        progress_cb = args.get("progress_cb")
        on_proc = args.get("on_proc")

        cfg = self.run_config_repo.get(model_name)
        if not cfg:
            return ActionResult.failure(f"No run profile config found for '{model_name}'")
        profile = cfg.profiles.get(profile_name)
        if not profile:
            return ActionResult.failure(f"Profile '{profile_name}' not found")
        extra_args = cfg.extra_args or []

        from llm_management.llama_cpp import benchmark_profile, test_profile_load, tool_call_profile_test

        for fw_name, entity in list(self.hub.entities.items()):
            if entity.is_running:
                if progress_cb:
                    progress_cb(f"Stopping {fw_name} server ...")
                try:
                    self.hub.stop(fw_name)
                    self.hub.refresh_all()
                except Exception:
                    pass

        success, message = test_profile_load(
            model_path,
            profile,
            extra_args=extra_args,
            progress_cb=progress_cb,
            on_proc=on_proc,
        )

        bench_message = ""
        tool_call_message = ""
        if success:
            bench_ok, bench_result = benchmark_profile(
                model_path,
                profile,
                progress_cb=progress_cb,
            )
            bench_message = bench_result
            if not bench_ok and progress_cb:
                progress_cb(bench_result)
            tool_ok, tool_result = tool_call_profile_test(
                model_path,
                profile,
                extra_args=extra_args,
                progress_cb=progress_cb,
            )
            tool_call_message = tool_result
            if not tool_ok and progress_cb:
                progress_cb(tool_result)

        target = self._get_llamacpp_default_target()
        if target is not None:
            try:
                if progress_cb:
                    progress_cb("Restoring default llama.cpp server ...")
                self._apply_llamacpp_target(
                    target["model_path"],
                    target["model_name"],
                    target["profile"],
                    target["extra_args"],
                    target["port"],
                    persist_default=False,
                    progress_cb=progress_cb,
                )
            except Exception as exc:
                if progress_cb:
                    progress_cb(f"Warning: could not restore default server: {exc}")

        return ActionResult.success(
            data={
                "success": success,
                "message": "\n".join(
                    part for part in [message, bench_message, tool_call_message] if part
                ),
            },
        )
        self._dir_repo.set_default("llama.cpp", model_name, profile.name)
        return True

    def start(self, name: str) -> None:
        self._start_framework(name)

    def stop(self, name: str) -> None:
        self.hub.stop(name)
