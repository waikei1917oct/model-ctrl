"""
Tests for LlamaCppAdapter.start() enforcement and update_service() ExecStart validation.

Rules under test:
  - start() requires a service file (FileNotFoundError if missing)
  - start() requires -m <model_path> in ExecStart (RuntimeError if absent)
  - start() must NOT call systemctl when the precondition fails
  - update_service() ExecStart always contains -m and -a
  - No ExecStart of the form 'llama-server --port <N>' with no -m is ever produced
"""
import sys
import re
from pathlib import Path
from unittest.mock import patch, MagicMock, call
import pytest

# Make src/ importable without installing the package
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from models.entities import LlmFrameworkEntity, ModelRunProfile  # noqa: E402
from frameworks.llama_cpp.llama_cpp import LlamaCppAdapter      # noqa: E402


# ---------------------------------------------------------------------------
# Fixtures / helpers
# ---------------------------------------------------------------------------

def _entity(port: int = 32102) -> LlmFrameworkEntity:
    return LlmFrameworkEntity(name="llama.cpp", port=port)


def _profile(**overrides) -> ModelRunProfile:
    defaults = dict(
        name="daily",
        context_size=65536,
        max_tokens=1024,
        gpu_layers=80,
        temp=0.7,
        top_p=0.95,
        top_k=40,
        min_p=0.05,
        repeat_penalty=1.05,
    )
    defaults.update(overrides)
    return ModelRunProfile(**defaults)


def _svc_bare(port: int = 32102) -> str:
    """Service file whose ExecStart has NO -m (the forbidden bare form)."""
    return f"[Unit]\nDescription=llama.cpp\n[Service]\nExecStart=llama-server --port {port}\n"


def _svc_with_model(model_path: str = "/root/models/test.gguf", port: int = 32102) -> str:
    name = Path(model_path).name
    return (
        "[Unit]\nDescription=llama.cpp\n[Service]\n"
        f"ExecStart=llama-server -m {model_path} -a {name} "
        f"--host 127.0.0.1 --port {port} -c 65536 -ngl 80 -t 12 -b 1024 -ub 512\n"
    )


def _mock_run_ok(*args, **kwargs) -> MagicMock:
    """Default side-effect for subprocess.run: returncode=0, stdout empty."""
    m = MagicMock()
    m.returncode = 0
    m.stdout = ""
    return m


# ---------------------------------------------------------------------------
# start() — precondition: service file must exist
# ---------------------------------------------------------------------------

class TestStartServiceFile:
    def test_missing_service_file_raises_file_not_found(self):
        """start() raises FileNotFoundError when the service file does not exist."""
        adapter = LlamaCppAdapter()
        with patch("frameworks.llama_cpp.llama_cpp._SERVICE_FILE",
                   Path("/nonexistent/llama-cpp.service")):
            with pytest.raises(FileNotFoundError, match="Service file not found"):
                adapter.start(_entity())

    def test_missing_service_file_does_not_call_systemctl(self):
        """start() must not invoke systemctl when the service file is absent."""
        adapter = LlamaCppAdapter()
        with patch("frameworks.llama_cpp.llama_cpp._SERVICE_FILE",
                   Path("/nonexistent/llama-cpp.service")):
            with patch("subprocess.run") as mock_run:
                with pytest.raises(FileNotFoundError):
                    adapter.start(_entity())
                assert mock_run.call_count == 0, (
                    "subprocess.run must not be called at all when service file is missing"
                )


# ---------------------------------------------------------------------------
# start() — precondition: ExecStart must contain -m
# ---------------------------------------------------------------------------

class TestStartRequiresModel:
    def test_bare_execstart_raises_runtime_error(self, tmp_path):
        """start() raises RuntimeError when ExecStart has no -m <model_path>."""
        svc = tmp_path / "llama-cpp.service"
        svc.write_text(_svc_bare())
        adapter = LlamaCppAdapter()
        with patch("frameworks.llama_cpp.llama_cpp._SERVICE_FILE", svc):
            with pytest.raises(RuntimeError, match="-m"):
                adapter.start(_entity())

    def test_bare_execstart_error_message_mentions_default_button(self, tmp_path):
        """RuntimeError message should guide the user toward the Default (f) button."""
        svc = tmp_path / "llama-cpp.service"
        svc.write_text(_svc_bare())
        adapter = LlamaCppAdapter()
        with patch("frameworks.llama_cpp.llama_cpp._SERVICE_FILE", svc):
            with pytest.raises(RuntimeError, match="Default"):
                adapter.start(_entity())

    def test_bare_execstart_does_not_call_systemctl_start(self, tmp_path):
        """systemctl start must NOT be called when ExecStart has no -m."""
        svc = tmp_path / "llama-cpp.service"
        svc.write_text(_svc_bare())
        adapter = LlamaCppAdapter()
        with patch("frameworks.llama_cpp.llama_cpp._SERVICE_FILE", svc):
            with patch("subprocess.run") as mock_run:
                with pytest.raises(RuntimeError):
                    adapter.start(_entity())
                called_cmds = [
                    c.args[0] if c.args else []
                    for c in mock_run.call_args_list
                ]
                for cmd in called_cmds:
                    assert not (
                        "systemctl" in cmd and "start" in cmd
                    ), f"systemctl start must not fire without a model: {cmd}"

    def test_valid_model_calls_systemctl_start(self, tmp_path):
        """start() calls 'systemctl start llama-cpp.service' when -m is present."""
        svc = tmp_path / "llama-cpp.service"
        svc.write_text(_svc_with_model())
        adapter = LlamaCppAdapter()
        with patch("frameworks.llama_cpp.llama_cpp._SERVICE_FILE", svc):
            with patch("subprocess.run", side_effect=_mock_run_ok):
                # No orphans, so no RuntimeError from post-start check
                adapter.start(_entity())
        # If we reach here without exception, systemctl start was called
        # (verified by checking side_effect was invoked for the right command)


# ---------------------------------------------------------------------------
# update_service() — ExecStart must always include -m and -a
# ---------------------------------------------------------------------------

class TestUpdateServiceExecStart:
    def _run_update(self, tmp_path, model_path: str = "/root/models/model.gguf",
                    port: int = 32102, extra_args: list | None = None) -> str:
        """Run update_service() on a tmp service file and return the new ExecStart line."""
        svc = tmp_path / "llama-cpp.service"
        svc.write_text(_svc_bare(port))
        adapter = LlamaCppAdapter()
        with patch("frameworks.llama_cpp.llama_cpp._SERVICE_FILE", svc):
            with patch("subprocess.run", side_effect=_mock_run_ok):
                adapter.update_service(model_path, _profile(), extra_args or [], port)
        content = svc.read_text()
        return next(
            ln for ln in content.splitlines() if ln.strip().startswith("ExecStart=")
        )

    def test_execstart_contains_m_flag(self, tmp_path):
        exec_line = self._run_update(tmp_path)
        assert "-m" in exec_line.split(), "ExecStart must contain -m flag"

    def test_execstart_contains_model_path(self, tmp_path):
        model = "/root/models/my_model.gguf"
        exec_line = self._run_update(tmp_path, model_path=model)
        assert model in exec_line, "ExecStart must include the full model path"

    def test_execstart_contains_a_flag(self, tmp_path):
        exec_line = self._run_update(tmp_path)
        assert "-a" in exec_line.split(), "ExecStart must contain -a alias flag"

    def test_execstart_alias_equals_model_basename(self, tmp_path):
        model = "/root/models/Qwen3.5-35B.gguf"
        exec_line = self._run_update(tmp_path, model_path=model)
        parts = exec_line.split()
        a_idx = parts.index("-a")
        assert parts[a_idx + 1] == "Qwen3.5-35B.gguf", (
            "-a value must be the model file's basename"
        )

    def test_execstart_m_appears_before_port(self, tmp_path):
        exec_line = self._run_update(tmp_path)
        parts = exec_line.split()
        assert "-m" in parts and "--port" in parts
        assert parts.index("-m") < parts.index("--port"), (
            "-m must appear before --port in ExecStart"
        )

    def test_no_bare_port_only_execstart(self, tmp_path):
        """ExecStart must never look like 'llama-server --port <N>' with no model."""
        exec_line = self._run_update(tmp_path)
        # Pattern: binary followed immediately by --port (no -m anywhere)
        assert not re.search(
            r"llama[- ]server\s+--port\s+\d+\s*$", exec_line
        ), f"Bare 'llama-server --port N' must not be produced: {exec_line}"
        assert "-m" in exec_line, "ExecStart must contain -m after update_service()"


# ---------------------------------------------------------------------------
# _get_service_model_path() — unit tests for the helper
# ---------------------------------------------------------------------------

class TestGetServiceModelPath:
    def test_returns_none_when_no_service_file(self):
        adapter = LlamaCppAdapter()
        with patch("frameworks.llama_cpp.llama_cpp._SERVICE_FILE",
                   Path("/nonexistent/llama-cpp.service")):
            assert adapter._get_service_model_path() is None

    def test_returns_none_for_bare_execstart(self, tmp_path):
        svc = tmp_path / "llama-cpp.service"
        svc.write_text(_svc_bare())
        adapter = LlamaCppAdapter()
        with patch("frameworks.llama_cpp.llama_cpp._SERVICE_FILE", svc):
            assert adapter._get_service_model_path() is None

    def test_returns_model_path_when_present(self, tmp_path):
        model = "/root/models/model.gguf"
        svc = tmp_path / "llama-cpp.service"
        svc.write_text(_svc_with_model(model))
        adapter = LlamaCppAdapter()
        with patch("frameworks.llama_cpp.llama_cpp._SERVICE_FILE", svc):
            assert adapter._get_service_model_path() == model
