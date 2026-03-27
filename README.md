# model-ctrl

`model-ctrl` is a local model runtime control plane extracted from a larger internal project.

It is intended to manage local LLM serving backends and expose a stable control surface for:

- model runtime discovery
- backend lifecycle management
- model run configuration
- resource-aware orchestration
- local API/TUI based operations

## Current Scope

This repository is focused on **local model infrastructure management**, not workflow orchestration.

Planned responsibilities include:

- managing frameworks such as `llama.cpp` and `Ollama`
- tracking model directories and run profiles
- starting/stopping local inference backends
- exposing status through an API layer
- supporting operator-facing TUI workflows

## Non-Goals

`model-ctrl` does **not** aim to be:

- a general-purpose agent framework
- a prompt orchestration system
- a workflow engine
- a replacement for OpenClaw

Those concerns should live in separate orchestration or application layers.

## Repository Layout

```text
src/
  api/             HTTP/API layer
  common/          shared helpers / common types
  frameworks/      backend framework integrations
  models/          model/runtime domain objects
  tui/             operator UI
  model_ctrl.py    top-level control surface
  service.py       service/bootstrap layer
  resource_manager.py
```

## Development Status

This project is currently under active extraction / refactoring.

Public documentation is intentionally minimal until the module boundaries settle.
Developer-oriented notes are kept out of the published README.

## License

TBD
