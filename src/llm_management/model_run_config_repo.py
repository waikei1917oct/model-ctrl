from __future__ import annotations

import json
from pathlib import Path

from llm_management.entities import ModelRunConfig, ModelRunProfile
from llm_management.model_dir_repo import ModelDirRepo

_CONFIG_HOME = Path.home() / ".model-ctrl"
_LEGACY_CONFIG_HOME = Path.home() / ".claw-ctrl"
_LEGACY_STORE_PATH = _CONFIG_HOME / "model_run_configs.json"
_CLAW_CTRL_LEGACY_STORE_PATH = _LEGACY_CONFIG_HOME / "model_run_configs.json"
_CONFIG_FILENAME = "model_run_config.json"


class ModelRunConfigRepo:
    """Persists per-model run profiles inside each model's directory."""

    def __init__(self) -> None:
        self._dir_repo = ModelDirRepo()

    def load_all(self) -> dict[str, ModelRunConfig]:
        """Return all discovered configs keyed by model name."""
        result: dict[str, ModelRunConfig] = {}
        model_root = self._get_llamacpp_model_root()
        if model_root and model_root.exists():
            for gguf in sorted(model_root.glob("**/*.gguf")):
                cfg = self.get(gguf.name, auto_create=False)
                if cfg is not None:
                    result[gguf.name] = cfg
        for model_name, cfg in self._load_legacy_all().items():
            result.setdefault(model_name, cfg)
        return result

    def get(self, model_name: str, auto_create: bool = True) -> ModelRunConfig | None:
        config_path = self._config_path_for_model(model_name)
        if config_path and config_path.exists():
            return self._read_config_file(model_name, config_path)

        legacy_cfg = self._load_legacy_all().get(model_name)
        if config_path and auto_create:
            cfg = legacy_cfg or ModelRunConfig(model_name=model_name)
            self._write_config_file(config_path, cfg)
            return cfg

        return legacy_cfg

    def save(self, config: ModelRunConfig) -> None:
        config_path = self._require_config_path(config.model_name)
        self._write_config_file(config_path, config)

    def delete(self, model_name: str) -> None:
        config_path = self._config_path_for_model(model_name)
        if config_path and config_path.exists():
            config_path.unlink()

    def upsert_profile(self, model_name: str, profile: ModelRunProfile) -> ModelRunConfig:
        """Add or replace a profile for a model. Creates config if not present."""
        cfg = self.get(model_name) or ModelRunConfig(model_name=model_name)
        cfg.profiles[profile.name] = profile
        self.save(cfg)
        return cfg

    def delete_profile(self, model_name: str, profile_name: str) -> None:
        cfg = self.get(model_name)
        if cfg:
            cfg.profiles.pop(profile_name, None)
            if cfg.default_profile == profile_name:
                cfg.default_profile = next(iter(cfg.profiles), "daily")
            self.save(cfg)

    def set_default_profile(self, model_name: str, profile_name: str) -> None:
        cfg = self.get(model_name)
        if cfg and profile_name in cfg.profiles:
            cfg.default_profile = profile_name
            self.save(cfg)

    def set_extra_args(self, model_name: str, args: list[str]) -> None:
        cfg = self.get(model_name) or ModelRunConfig(model_name=model_name)
        cfg.extra_args = args
        self.save(cfg)

    def _get_llamacpp_model_root(self) -> Path | None:
        model_dir = self._dir_repo.get("llama.cpp")
        if model_dir:
            return Path(model_dir)
        return None

    def _config_path_for_model(self, model_name: str) -> Path | None:
        model_root = self._get_llamacpp_model_root()
        if model_root is None:
            return None

        preferred_dir = model_root / Path(model_name).stem
        if preferred_dir.exists():
            return preferred_dir / _CONFIG_FILENAME

        for gguf in model_root.glob("**/*.gguf"):
            if gguf.name == model_name:
                return gguf.parent / _CONFIG_FILENAME
        return None

    def _require_config_path(self, model_name: str) -> Path:
        config_path = self._config_path_for_model(model_name)
        if config_path is None:
            raise FileNotFoundError(f"Model directory not found for '{model_name}'")
        config_path.parent.mkdir(parents=True, exist_ok=True)
        return config_path

    def _load_legacy_all(self) -> dict[str, ModelRunConfig]:
        source = _LEGACY_STORE_PATH if _LEGACY_STORE_PATH.exists() else _CLAW_CTRL_LEGACY_STORE_PATH
        if not source.exists():
            return {}
        try:
            raw = json.loads(source.read_text())
        except Exception:
            return {}
        result: dict[str, ModelRunConfig] = {}
        for model_name, cfg in raw.items():
            result[model_name] = self._decode_config(model_name, cfg)
        return result

    def _read_config_file(self, model_name: str, path: Path) -> ModelRunConfig | None:
        try:
            raw = json.loads(path.read_text())
        except Exception:
            return None
        return self._decode_config(model_name, raw)

    def _write_config_file(self, path: Path, config: ModelRunConfig) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(self._encode_config(config), indent=2))
        tmp.replace(path)

    @staticmethod
    def _decode_config(model_name: str, cfg: dict) -> ModelRunConfig:
        profiles: dict[str, ModelRunProfile] = {}
        for pname, pdata in cfg.get("profiles", {}).items():
            profiles[pname] = ModelRunProfile(
                name=pname,
                context_size=pdata.get("context_size", 65536),
                max_tokens=pdata.get("max_tokens", 1024),
                gpu_layers=pdata.get("gpu_layers", 80),
                temp=pdata.get("temp", 0.7),
                top_p=pdata.get("top_p", 0.95),
                top_k=pdata.get("top_k", 40),
                min_p=pdata.get("min_p", 0.05),
                repeat_penalty=pdata.get("repeat_penalty", 1.05),
            )
        return ModelRunConfig(
            model_name=model_name,
            default_profile=cfg.get("default_profile", "daily"),
            profiles=profiles,
            extra_args=cfg.get("extra_args", []),
        )

    @staticmethod
    def _encode_config(config: ModelRunConfig) -> dict:
        return {
            "default_profile": config.default_profile,
            "extra_args": config.extra_args,
            "profiles": {
                pname: {
                    "context_size": profile.context_size,
                    "max_tokens": profile.max_tokens,
                    "gpu_layers": profile.gpu_layers,
                    "temp": profile.temp,
                    "top_p": profile.top_p,
                    "top_k": profile.top_k,
                    "min_p": profile.min_p,
                    "repeat_penalty": profile.repeat_penalty,
                }
                for pname, profile in config.profiles.items()
            },
        }
