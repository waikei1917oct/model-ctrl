#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import sys
import time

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

    args = parser.parse_args()

    if args.command == "tui":
        from tui.app import run_tui

        run_tui()
        return

    from system.system import System

    system = System()
    if args.command == "interactive":
        system.llm.run_interactive()
    elif args.command == "status":
        system.print_status()
    elif args.command == "daemon":
        if args.once:
            print(json.dumps(system.llm.run_daemon(), indent=2))
            return
        while True:
            print(json.dumps(system.llm.run_daemon(), indent=2), flush=True)
            time.sleep(30)
    else:
        parser.print_help()
        sys.exit(1)


if __name__ == "__main__":
    main()
