from __future__ import annotations

import json
from urllib.parse import parse_qs, urlparse

from service import ModelCtrlService


def _serialize_profile(profile) -> dict:
    return {
        "name": profile.name,
        "context_size": profile.context_size,
        "max_tokens": profile.max_tokens,
        "gpu_layers": profile.gpu_layers,
        "temp": profile.temp,
        "top_p": profile.top_p,
        "top_k": profile.top_k,
        "min_p": profile.min_p,
        "repeat_penalty": profile.repeat_penalty,
    }


def _serialize_config(cfg) -> dict | None:
    if cfg is None:
        return None
    return {
        "model_name": cfg.model_name,
        "default_profile": cfg.default_profile,
        "extra_args": list(cfg.extra_args),
        "profiles": {
            name: _serialize_profile(profile)
            for name, profile in cfg.profiles.items()
        },
    }


def _serialize_model(model) -> dict:
    return {
        "name": model.name,
        "size_bytes": model.size_bytes,
        "framework": model.framework,
        "full_path": model.full_path,
    }


def _serialize_instance(instance, cfg=None, profile_name: str | None = None) -> dict:
    selected_profile = None
    if cfg is not None:
        effective_profile = profile_name or cfg.default_profile
        selected_profile = cfg.profiles.get(effective_profile)
    return {
        "name": instance.name,
        "framework": instance.framework,
        "full_path": instance.full_path,
        "size_bytes": instance.size_bytes,
        "is_active": instance.is_active,
        "default_profile": instance.default_profile,
        "profile_count": instance.profile_count,
        "extra_args": list(instance.extra_args),
        "selected_profile": _serialize_profile(selected_profile) if selected_profile else None,
        "config": _serialize_config(cfg),
    }


def _read_json(handler) -> dict:
    length = int(handler.headers.get("Content-Length", "0") or "0")
    if length <= 0:
        return {}
    raw = handler.rfile.read(length)
    if not raw:
        return {}
    return json.loads(raw.decode("utf-8"))


def _write(handler, status: int, payload: dict) -> None:
    body = json.dumps(payload).encode("utf-8")
    handler.send_response(status)
    handler.send_header("Content-Type", "application/json")
    handler.send_header("Content-Length", str(len(body)))
    handler.end_headers()
    handler.wfile.write(body)


def handle_request(handler) -> None:
    ctrl = handler.server.model_ctrl
    parsed = urlparse(handler.path)
    path = parsed.path
    method = handler.command
    query = parse_qs(parsed.query)

    if method == "GET" and path == "/status":
        return _write(handler, 200, ctrl.status())
    if method == "GET" and path == "/service":
        svc = ModelCtrlService()
        return _write(handler, 200, svc.status())
    if path == "/service/install" and method == "POST":
        svc = ModelCtrlService()
        svc.install()
        return _write(handler, 200, {"ok": True, "status": svc.status()})
    if path == "/service/uninstall" and method == "POST":
        svc = ModelCtrlService()
        svc.uninstall()
        return _write(handler, 200, {"ok": True, "status": svc.status()})
    if path == "/service/start" and method == "POST":
        svc = ModelCtrlService()
        svc.start()
        return _write(handler, 200, {"ok": True, "status": svc.status()})
    if path == "/service/stop" and method == "POST":
        svc = ModelCtrlService()
        svc.stop()
        return _write(handler, 200, {"ok": True, "status": svc.status()})
    if path == "/service/restart" and method == "POST":
        svc = ModelCtrlService()
        svc.restart()
        return _write(handler, 200, {"ok": True, "status": svc.status()})
    if method == "GET" and path == "/resources":
        return _write(handler, 200, ctrl.resources.get_summary())
    if method == "GET" and path == "/frameworks":
        frameworks = []
        ctrl.refresh_all()
        for entity in ctrl.hub.list_all():
            frameworks.append(
                {
                    "name": entity.name,
                    "port": entity.port,
                    "is_running": entity.is_running,
                    "is_installed": entity.is_installed,
                    "active_model": entity.active_model,
                    "model_dir": entity.model_dir,
                    "models": [model.name for model in entity.available_models],
                }
            )
        return _write(handler, 200, {"frameworks": frameworks})

    if path.startswith("/frameworks/"):
        parts = [part for part in path.split("/") if part]
        if len(parts) == 2 and method == "GET":
            framework = ctrl.hub.get(parts[1])
            if framework is None:
                return _write(handler, 404, {"error": "framework not found"})
            ctrl.hub.refresh_all()
            return _write(
                handler,
                200,
                {
                    "name": framework.name,
                    "port": framework.port,
                    "is_running": framework.is_running,
                    "is_installed": framework.is_installed,
                    "active_model": framework.active_model,
                    "model_dir": framework.model_dir,
                    "models": [model.name for model in framework.available_models],
                },
            )
        if len(parts) == 3 and parts[2] == "models" and method == "GET":
            framework = ctrl.hub.get(parts[1])
            if framework is None:
                return _write(handler, 404, {"error": "framework not found"})
            ctrl.hub.refresh_all()
            return _write(handler, 200, {"models": [model.name for model in framework.available_models]})
        if len(parts) == 3 and parts[2] == "start" and method == "POST":
            result = ctrl.run_action("start_framework", {"framework_name": parts[1]})
            return _write(handler, 200 if result.ok else 400, {"ok": result.ok, "message": result.message, "error": result.error})
        if len(parts) == 3 and parts[2] == "stop" and method == "POST":
            result = ctrl.run_action("stop_framework", {"framework_name": parts[1]})
            return _write(handler, 200 if result.ok else 400, {"ok": result.ok, "message": result.message, "error": result.error})
        if len(parts) == 3 and parts[2] == "restart" and method == "POST":
            stop_result = ctrl.run_action("stop_framework", {"framework_name": parts[1]})
            if not stop_result.ok:
                return _write(handler, 400, {"ok": False, "message": stop_result.message, "error": stop_result.error})
            start_result = ctrl.run_action("start_framework", {"framework_name": parts[1]})
            return _write(handler, 200 if start_result.ok else 400, {"ok": start_result.ok, "message": start_result.message, "error": start_result.error})
        if len(parts) == 3 and parts[2] == "start-model" and method == "POST":
            payload = _read_json(handler)
            if parts[1] != "llama.cpp":
                return _write(handler, 400, {"error": "start-model is currently implemented for llama.cpp only"})
            result = ctrl.run_action("set_llamacpp_default", {"model_name": payload.get("model")})
            return _write(handler, 200 if result.ok else 400, {"ok": result.ok, "message": result.message, "error": result.error})
        if len(parts) == 4 and parts[2] == "models" and method == "GET":
            framework = ctrl.hub.get(parts[1])
            if framework is None:
                return _write(handler, 404, {"error": "framework not found"})
            ctrl.hub.refresh_all()
            model = next((item for item in framework.available_models if item.name == parts[3]), None)
            if model is None:
                return _write(handler, 404, {"error": "model not found"})
            payload = _serialize_model(model)
            if parts[1] == "llama.cpp":
                profile_name = (query.get("profile") or [None])[0]
                instance_result = ctrl.run_action(
                    "get_model_instance",
                    {"framework_name": "llama.cpp", "model_name": parts[3]},
                )
                if instance_result.ok:
                    payload["instance"] = _serialize_instance(
                        instance_result.data["instance"],
                        instance_result.data.get("config"),
                        profile_name=profile_name,
                    )
            return _write(handler, 200, payload)
        if len(parts) == 3 and parts[2] == "pull" and method == "POST":
            payload = _read_json(handler)
            result = ctrl.run_action(
                "pull_model",
                {"framework_name": parts[1], "model_name": payload.get("model_name") or payload.get("model")},
            )
            return _write(handler, 200 if result.ok else 400, {"ok": result.ok, "message": result.message, "error": result.error})
        if len(parts) == 4 and parts[2] == "models" and method == "DELETE":
            result = ctrl.run_action("delete_model", {"framework_name": parts[1], "model_name": parts[3]})
            return _write(handler, 200 if result.ok else 400, {"ok": result.ok, "message": result.message, "error": result.error})

    if path.startswith("/models/"):
        parts = [part for part in path.split("/") if part]
        model_name = parts[1] if len(parts) > 1 else ""
        if len(parts) == 3 and parts[2] == "profiles" and method == "GET":
            cfg = ctrl.run_config_repo.get(model_name)
            return _write(handler, 200, {"config": _serialize_config(cfg)})
        if len(parts) == 3 and parts[2] == "profiles" and method == "POST":
            payload = _read_json(handler)
            result = ctrl.run_action("save_model_profile", {"model_name": model_name, "profile": payload})
            return _write(handler, 200 if result.ok else 400, {"ok": result.ok, "message": result.message, "error": result.error})
        if len(parts) == 4 and parts[2] == "profiles" and method == "DELETE":
            result = ctrl.run_action("delete_model_profile", {"model_name": model_name, "profile_name": parts[3]})
            return _write(handler, 200 if result.ok else 400, {"ok": result.ok, "message": result.message, "error": result.error})
        if len(parts) == 3 and parts[2] == "default-profile" and method == "PUT":
            payload = _read_json(handler)
            result = ctrl.run_action("set_default_model_profile", {"model_name": model_name, "profile_name": payload.get("profile_name") or payload.get("profile")})
            return _write(handler, 200 if result.ok else 400, {"ok": result.ok, "message": result.message, "error": result.error})
        if len(parts) == 3 and parts[2] == "extra-args" and method == "PUT":
            payload = _read_json(handler)
            result = ctrl.run_action("set_model_extra_args", {"model_name": model_name, "extra_args": payload.get("extra_args") or []})
            return _write(handler, 200 if result.ok else 400, {"ok": result.ok, "message": result.message, "error": result.error})
        if len(parts) == 3 and parts[2] == "test" and method == "POST":
            payload = _read_json(handler)
            result = ctrl.run_action(
                "test_model_profile",
                {
                    "model_name": model_name,
                    "profile_name": payload.get("profile_name") or payload.get("profile"),
                    "model_path": payload.get("model_path"),
                },
            )
            return _write(handler, 200 if result.ok else 400, {"ok": result.ok, "data": result.data, "error": result.error})

    if path == "/config" and method == "GET":
        return _write(
            handler,
            200,
            {
                "dirs": ctrl.dir_repo.load(),
                "ports": {name: ctrl.dir_repo.get_port(name) for name in ("llama.cpp", "ollama")},
                "defaults": {"llama.cpp": ctrl.dir_repo.get_default("llama.cpp")},
                "api_port": ctrl.dir_repo.get_api_port(),
            },
        )
    if path.startswith("/config/port/") and method == "PUT":
        framework = path.rsplit("/", 1)[-1]
        payload = _read_json(handler)
        result = ctrl.run_action("change_port", {"framework_name": framework, "port": payload.get("port")})
        return _write(handler, 200 if result.ok else 400, {"ok": result.ok, "message": result.message, "error": result.error})
    if path.startswith("/config/model-dir/") and method == "PUT":
        framework = path.rsplit("/", 1)[-1]
        payload = _read_json(handler)
        result = ctrl.run_action(
            "set_model_dir",
            {
                "framework_name": framework,
                "new_dir": payload.get("new_dir"),
                "move_existing": payload.get("move_existing", True),
            },
        )
        return _write(handler, 200 if result.ok else 400, {"ok": result.ok, "message": result.message, "error": result.error})
    if path.startswith("/config/default/") and method == "PUT":
        framework = path.rsplit("/", 1)[-1]
        payload = _read_json(handler)
        if framework != "llama.cpp":
            return _write(handler, 400, {"error": "default model is currently implemented for llama.cpp only"})
        result = ctrl.run_action("set_llamacpp_default", {"model_name": payload.get("model")})
        return _write(handler, 200 if result.ok else 400, {"ok": result.ok, "message": result.message, "error": result.error})
    if path == "/config/api-port" and method == "PUT":
        payload = _read_json(handler)
        ctrl.dir_repo.set_api_port(int(payload.get("port")))
        return _write(handler, 200, {"ok": True, "port": ctrl.dir_repo.get_api_port()})

    return _write(handler, 404, {"error": f"unhandled route: {method} {path}"})
