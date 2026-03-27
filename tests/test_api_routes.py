import http.client
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from api.server import ApiServer  # noqa: E402
from common.action_result import ActionResult  # noqa: E402
from models.entities import (  # noqa: E402
    LlmFrameworkEntity,
    ModelEntity,
    ModelInstanceEntity,
    ModelRunConfig,
    ModelRunProfile,
)


class FakeResources:
    def get_summary(self) -> dict:
        return {"cpu": "ok", "memory": "ok"}


class FakeDirRepo:
    def get_api_port(self) -> int:
        return 7842

    def load(self) -> dict:
        return {"ollama": "/models/ollama", "llama.cpp": "/models/gguf"}

    def get_port(self, name: str) -> int:
        return {"ollama": 11434, "llama.cpp": 8080}[name]

    def get_default(self, name: str) -> dict:
        if name != "llama.cpp":
            return {}
        return {"model": "alpha.gguf", "profile": "general"}


class FakeRunConfigRepo:
    def __init__(self) -> None:
        self._cfg = ModelRunConfig(
            model_name="alpha.gguf",
            default_profile="general",
            profiles={
                "general": ModelRunProfile(
                    name="general",
                    context_size=8192,
                    max_tokens=2048,
                    gpu_layers=60,
                    temp=0.7,
                    top_p=0.9,
                    top_k=40,
                    min_p=0.05,
                    repeat_penalty=1.1,
                ),
                "coding": ModelRunProfile(
                    name="coding",
                    context_size=16384,
                    max_tokens=4096,
                    gpu_layers=80,
                    temp=0.2,
                    top_p=0.95,
                    top_k=20,
                    min_p=0.0,
                    repeat_penalty=1.05,
                ),
            },
            extra_args=["--jinja"],
        )

    def get(self, model_name: str):
        if model_name == "alpha.gguf":
            return self._cfg
        return None


class FakeHub:
    def __init__(self) -> None:
        self.ollama = LlmFrameworkEntity(
            name="ollama",
            port=11434,
            is_running=True,
            is_installed=True,
            active_model="qwen2.5:7b",
            available_models=[
                ModelEntity(name="qwen2.5:7b", size_bytes=7 * 1024**3, framework="ollama"),
            ],
            model_dir="/models/ollama",
        )
        self.llama = LlmFrameworkEntity(
            name="llama.cpp",
            port=8080,
            is_running=False,
            is_installed=True,
            active_model="alpha.gguf",
            available_models=[
                ModelEntity(
                    name="alpha.gguf",
                    size_bytes=11 * 1024**3,
                    framework="llama.cpp",
                    full_path="/models/gguf/alpha/alpha.gguf",
                ),
                ModelEntity(
                    name="beta.gguf",
                    size_bytes=9 * 1024**3,
                    framework="llama.cpp",
                    full_path="/models/gguf/beta/beta.gguf",
                ),
            ],
            model_dir="/models/gguf",
        )
        self.entities = {"ollama": self.ollama, "llama.cpp": self.llama}

    def refresh_all(self):
        return self.list_all()

    def list_all(self):
        return [self.ollama, self.llama]

    def get(self, name: str):
        return self.entities.get(name)


class FakeModelCtrl:
    def __init__(self) -> None:
        self.resources = FakeResources()
        self.dir_repo = FakeDirRepo()
        self.run_config_repo = FakeRunConfigRepo()
        self.hub = FakeHub()
        self.action_calls: list[tuple[str, dict]] = []

    def refresh_all(self) -> None:
        self.hub.refresh_all()

    def status(self) -> dict:
        return {
            "frameworks": [
                {"name": "ollama", "running": self.hub.ollama.is_running},
                {"name": "llama.cpp", "running": self.hub.llama.is_running},
            ],
            "resources": self.resources.get_summary(),
        }

    def run_action(self, action: str, args: dict | None = None) -> ActionResult:
        args = args or {}
        self.action_calls.append((action, dict(args)))
        if action == "start_framework":
            entity = self.hub.get(args["framework_name"])
            entity.is_running = True
            return ActionResult.success(f"Starting {entity.name}", {"framework": entity})
        if action == "stop_framework":
            entity = self.hub.get(args["framework_name"])
            entity.is_running = False
            return ActionResult.success(f"Stopped {entity.name}", {"framework": entity})
        if action == "get_model_instance":
            cfg = self.run_config_repo.get(args["model_name"])
            instance = ModelInstanceEntity(
                name="alpha.gguf",
                framework="llama.cpp",
                full_path="/models/gguf/alpha/alpha.gguf",
                size_bytes=11 * 1024**3,
                is_active=True,
                default_profile="general",
                profile_count=len(cfg.profiles),
                extra_args=list(cfg.extra_args),
            )
            return ActionResult.success(data={"instance": instance, "config": cfg})
        if action == "test_model_profile":
            return ActionResult.success(
                data={
                    "success": True,
                    "message": f"tested {args['model_name']} / {args['profile_name']}",
                }
            )
        raise AssertionError(f"Unexpected action: {action}")


class FakeService:
    installed = False
    active = False
    enabled = False
    pid = None
    since = None

    def install(self) -> None:
        type(self).installed = True
        type(self).enabled = True
        type(self).since = "Fri 2026-03-27 19:10:54 UTC"

    def uninstall(self) -> None:
        type(self).installed = False
        type(self).active = False
        type(self).enabled = False
        type(self).pid = None
        type(self).since = None

    def start(self) -> None:
        type(self).active = True
        type(self).pid = 503571

    def stop(self) -> None:
        type(self).active = False
        type(self).pid = None

    def restart(self) -> None:
        type(self).active = True
        type(self).pid = 503572

    def status(self) -> dict:
        return {
            "name": "model-ctrl",
            "installed": type(self).installed,
            "active": type(self).active,
            "enabled": type(self).enabled,
            "since": type(self).since,
            "pid": type(self).pid,
        }


@pytest.fixture()
def api_client(monkeypatch):
    import api.routes as routes

    FakeService.installed = False
    FakeService.active = False
    FakeService.enabled = False
    FakeService.pid = None
    FakeService.since = None
    monkeypatch.setattr(routes, "ModelCtrlService", FakeService)

    ctrl = FakeModelCtrl()
    server = ApiServer(ctrl, port=0)
    server.start()

    def request(method: str, path: str, payload: dict | None = None):
        conn = http.client.HTTPConnection("127.0.0.1", server.port, timeout=5)
        body = None
        headers = {}
        if payload is not None:
            body = json.dumps(payload)
            headers["Content-Type"] = "application/json"
        conn.request(method, path, body=body, headers=headers)
        response = conn.getresponse()
        data = json.loads(response.read().decode("utf-8"))
        conn.close()
        return response.status, data

    try:
        yield ctrl, request
    finally:
        server.stop()


def test_service_install_status_start_restart_stop_uninstall(api_client):
    _ctrl, request = api_client

    status, payload = request("GET", "/service")
    assert status == 200
    assert payload["installed"] is False
    assert payload["active"] is False

    status, payload = request("POST", "/service/install")
    assert status == 200
    assert payload["status"]["installed"] is True
    assert payload["status"]["enabled"] is True

    status, payload = request("POST", "/service/start")
    assert status == 200
    assert payload["status"]["active"] is True
    assert payload["status"]["pid"] == 503571

    status, payload = request("POST", "/service/restart")
    assert status == 200
    assert payload["status"]["active"] is True
    assert payload["status"]["pid"] == 503572

    status, payload = request("POST", "/service/stop")
    assert status == 200
    assert payload["status"]["active"] is False
    assert payload["status"]["pid"] is None

    status, payload = request("POST", "/service/uninstall")
    assert status == 200
    assert payload["status"]["installed"] is False
    assert payload["status"]["enabled"] is False


def test_framework_status_and_start_stop_restart(api_client):
    ctrl, request = api_client

    status, payload = request("GET", "/frameworks")
    assert status == 200
    frameworks = {item["name"]: item for item in payload["frameworks"]}
    assert frameworks["ollama"]["is_running"] is True
    assert frameworks["llama.cpp"]["is_running"] is False

    status, payload = request("POST", "/frameworks/ollama/stop")
    assert status == 200
    assert payload["ok"] is True
    assert ctrl.hub.ollama.is_running is False

    status, payload = request("POST", "/frameworks/ollama/start")
    assert status == 200
    assert payload["ok"] is True
    assert ctrl.hub.ollama.is_running is True

    status, payload = request("POST", "/frameworks/llama.cpp/restart")
    assert status == 200
    assert payload["ok"] is True
    assert ctrl.hub.llama.is_running is True
    assert ("stop_framework", {"framework_name": "llama.cpp"}) in ctrl.action_calls
    assert ("start_framework", {"framework_name": "llama.cpp"}) in ctrl.action_calls


def test_llamacpp_list_models_and_read_model_with_profile(api_client):
    _ctrl, request = api_client

    status, payload = request("GET", "/frameworks/llama.cpp/models")
    assert status == 200
    assert payload["models"] == ["alpha.gguf", "beta.gguf"]

    status, payload = request("GET", "/frameworks/llama.cpp/models/alpha.gguf?profile=coding")
    assert status == 200
    assert payload["name"] == "alpha.gguf"
    assert payload["full_path"] == "/models/gguf/alpha/alpha.gguf"
    assert payload["instance"]["default_profile"] == "general"
    assert payload["instance"]["selected_profile"]["name"] == "coding"
    assert payload["instance"]["selected_profile"]["gpu_layers"] == 80
    assert payload["instance"]["config"]["extra_args"] == ["--jinja"]


def test_llamacpp_profiles_and_profile_test(api_client):
    _ctrl, request = api_client

    status, payload = request("GET", "/models/alpha.gguf/profiles")
    assert status == 200
    assert payload["config"]["default_profile"] == "general"
    assert sorted(payload["config"]["profiles"]) == ["coding", "general"]
    assert payload["config"]["profiles"]["coding"]["context_size"] == 16384

    status, payload = request(
        "POST",
        "/models/alpha.gguf/test",
        {"profile_name": "coding", "model_path": "/models/gguf/alpha/alpha.gguf"},
    )
    assert status == 200
    assert payload["ok"] is True
    assert payload["data"]["success"] is True
    assert payload["data"]["message"] == "tested alpha.gguf / coding"
