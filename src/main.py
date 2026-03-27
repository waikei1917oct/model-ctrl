#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.error
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def _bootstrap_local_venv() -> None:
    src_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(src_dir)
    venv_lib = os.path.join(project_root, ".venv", "lib")
    if not os.path.isdir(venv_lib):
        return
    for entry in os.listdir(venv_lib):
        site_packages = os.path.join(venv_lib, entry, "site-packages")
        if os.path.isdir(site_packages):
            sys.path.insert(0, site_packages)


_bootstrap_local_venv()


def main() -> None:
    parser = argparse.ArgumentParser(prog="model-ctrl")
    sub = parser.add_subparsers(dest="command")

    sub.add_parser("tui", help="Launch the standalone LLM TUI")
    interactive = sub.add_parser("interactive", help="Run minimal interactive mode")
    interactive.add_argument("module", choices=["llm"])
    sub.add_parser("status", help="Print current LLM status as JSON")
    daemon = sub.add_parser("daemon", help="Run the standalone LLM daemon loop")
    daemon.add_argument("--once", action="store_true", help="Run one daemon cycle only")
    service = sub.add_parser("service", help="Manage model-ctrl systemd service")
    service.add_argument("action", choices=["install", "uninstall", "start", "stop", "restart", "status"])

    args = parser.parse_args()

    if args.command in {None, "tui"}:
        from tui.app import run_tui

        run_tui()
        return

    from model_ctrl import ModelCtrl

    model_ctrl = ModelCtrl()
    if args.command == "interactive":
        model_ctrl.run_interactive()
    elif args.command == "status":
        port = model_ctrl.dir_repo.get_api_port()
        url = f"http://127.0.0.1:{port}/status"
        try:
            with urllib.request.urlopen(url, timeout=2) as response:
                print(response.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError):
            print(json.dumps(model_ctrl.status(), indent=2))
    elif args.command == "daemon":
        if args.once:
            print(json.dumps(model_ctrl.status(), indent=2))
            return
        model_ctrl.daemon_run()
    elif args.command == "service":
        from service import ModelCtrlService

        svc = ModelCtrlService()
        if args.action == "install":
            svc.install()
            print("model-ctrl service installed and enabled.")
        elif args.action == "uninstall":
            svc.uninstall()
            print("model-ctrl service removed.")
        elif args.action == "start":
            svc.start()
            print("model-ctrl service started.")
        elif args.action == "stop":
            svc.stop()
            print("model-ctrl service stopped.")
        elif args.action == "restart":
            svc.restart()
            print("model-ctrl service restarted.")
        elif args.action == "status":
            print(svc.status_json())
    else:
        parser.print_help()
        sys.exit(1)


if __name__ == "__main__":
    main()
