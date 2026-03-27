from __future__ import annotations

import json
import subprocess
from pathlib import Path


class ModelCtrlService:
    """Manage the model-ctrl systemd service."""

    SERVICE_NAME = "model-ctrl"
    SERVICE_PATH = Path("/etc/systemd/system/model-ctrl.service")
    EXEC_PATH = Path("/root/projects/model-ctrl/src/main.py")
    WORKDIR = Path("/root/projects/model-ctrl")

    @property
    def service_file_content(self) -> str:
        return f"""\
[Unit]
Description=model-ctrl - local LLM infrastructure daemon
After=network.target

[Service]
Type=simple
User=root
WorkingDirectory={self.WORKDIR}
ExecStart=/usr/bin/python3 {self.EXEC_PATH} daemon
Restart=always
RestartSec=5
StandardOutput=journal
StandardError=journal
SyslogIdentifier=model-ctrl

[Install]
WantedBy=multi-user.target
"""

    def install(self) -> None:
        self.SERVICE_PATH.write_text(self.service_file_content)
        subprocess.run(["systemctl", "daemon-reload"], capture_output=True, check=False)
        subprocess.run(["systemctl", "enable", self.SERVICE_NAME], capture_output=True, check=False)

    def uninstall(self) -> None:
        subprocess.run(["systemctl", "stop", self.SERVICE_NAME], capture_output=True, check=False)
        subprocess.run(["systemctl", "disable", self.SERVICE_NAME], capture_output=True, check=False)
        if self.SERVICE_PATH.exists():
            self.SERVICE_PATH.unlink()
        subprocess.run(["systemctl", "daemon-reload"], capture_output=True, check=False)

    def start(self) -> None:
        subprocess.run(["systemctl", "start", self.SERVICE_NAME], capture_output=True, check=False)

    def stop(self) -> None:
        subprocess.run(["systemctl", "stop", self.SERVICE_NAME], capture_output=True, check=False)

    def restart(self) -> None:
        subprocess.run(["systemctl", "restart", self.SERVICE_NAME], capture_output=True, check=False)

    def is_installed(self) -> bool:
        return self.SERVICE_PATH.exists()

    def status(self) -> dict:
        result = {
            "name": self.SERVICE_NAME,
            "installed": self.is_installed(),
            "active": False,
            "enabled": False,
            "since": None,
            "pid": None,
        }
        if not result["installed"]:
            return result
        try:
            active_result = subprocess.run(
                ["systemctl", "is-active", self.SERVICE_NAME],
                capture_output=True,
                text=True,
                check=False,
            )
            result["active"] = active_result.stdout.strip() == "active"

            enabled_result = subprocess.run(
                ["systemctl", "is-enabled", self.SERVICE_NAME],
                capture_output=True,
                text=True,
                check=False,
            )
            result["enabled"] = enabled_result.stdout.strip() == "enabled"

            show_result = subprocess.run(
                ["systemctl", "show", self.SERVICE_NAME, "--property=ActiveEnterTimestamp,MainPID"],
                capture_output=True,
                text=True,
                check=False,
            )
            for line in show_result.stdout.splitlines():
                if line.startswith("ActiveEnterTimestamp="):
                    value = line.split("=", 1)[1].strip()
                    result["since"] = value or None
                elif line.startswith("MainPID="):
                    value = line.split("=", 1)[1].strip()
                    if value.isdigit() and int(value) > 0:
                        result["pid"] = int(value)
        except Exception:
            pass
        return result

    def status_json(self) -> str:
        return json.dumps(self.status(), indent=2)
