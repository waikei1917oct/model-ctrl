# model-ctrl

Standalone LLM management extracted from `claw-ctrl`.

## Included

- `llm_management` module
- standalone CLI entrypoint at `src/main.py`
- standalone Textual wrapper for the LLM TUI

## Commands

```bash
python3 src/main.py status
python3 src/main.py interactive llm
python3 src/main.py daemon --once
python3 src/main.py tui
```

## Notes

- Runtime config now writes to `~/.model-ctrl/llm_dirs.json`.
- Legacy config under `~/.claw-ctrl/` is still read as fallback.
- This extraction keeps the original `llm_management` package name to minimize code churn.
- OpenClaw integration has been removed from this project.
