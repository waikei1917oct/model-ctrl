# model-ctrl API

HTTP API for controlling `model-ctrl`, `ollama`, and `llama.cpp`.

Base URL:

```text
http://127.0.0.1:7842
```

If you changed the API port in config, replace `7842` with your actual port.

## Before You Call the API

Start the daemon first:

```bash
python3 /root/projects/model-ctrl/src/main.py daemon
```

Or run it as a systemd service:

```bash
systemctl start model-ctrl
```

Quick health check:

```bash
curl http://127.0.0.1:7842/status
```

## Response Style

Most control endpoints return:

```json
{
  "ok": true,
  "message": "..."
}
```

Failure responses usually return:

```json
{
  "ok": false,
  "error": "..."
}
```

Some read endpoints return plain structured JSON objects instead.

## Python Example

```python
import json
import urllib.request

base = "http://127.0.0.1:7842"

with urllib.request.urlopen(f"{base}/frameworks") as response:
    data = json.load(response)
    print(json.dumps(data, indent=2, ensure_ascii=False))
```

POST example:

```python
import json
import urllib.request

base = "http://127.0.0.1:7842"
payload = json.dumps({"model": "Qwen3.gguf"}).encode("utf-8")

request = urllib.request.Request(
    f"{base}/frameworks/llama.cpp/start-model",
    data=payload,
    headers={"Content-Type": "application/json"},
    method="POST",
)

with urllib.request.urlopen(request) as response:
    print(json.load(response))
```

## 1. Status and Resources

### `GET /status`

Get the daemon's current framework and resource summary.

```bash
curl http://127.0.0.1:7842/status
```

### `GET /resources`

Get hardware resource summary only.

```bash
curl http://127.0.0.1:7842/resources
```

## 2. model-ctrl Service

These endpoints control `model-ctrl.service`.

### `GET /service`

Show service status.

```bash
curl http://127.0.0.1:7842/service
```

Example response:

```json
{
  "name": "model-ctrl",
  "installed": true,
  "active": true,
  "enabled": true,
  "since": "Fri 2026-03-27 19:10:54 UTC",
  "pid": 503571
}
```

### `POST /service/install`

Install and enable the service.

```bash
curl -X POST http://127.0.0.1:7842/service/install
```

### `POST /service/uninstall`

Stop, disable, and remove the service.

```bash
curl -X POST http://127.0.0.1:7842/service/uninstall
```

### `POST /service/start`

```bash
curl -X POST http://127.0.0.1:7842/service/start
```

### `POST /service/stop`

```bash
curl -X POST http://127.0.0.1:7842/service/stop
```

### `POST /service/restart`

```bash
curl -X POST http://127.0.0.1:7842/service/restart
```

## 3. Framework Overview

### `GET /frameworks`

List all managed frameworks and their runtime state.

```bash
curl http://127.0.0.1:7842/frameworks
```

### `GET /frameworks/<framework>`

Show one framework.

Supported framework names:

- `ollama`
- `llama.cpp`

Examples:

```bash
curl http://127.0.0.1:7842/frameworks/ollama
curl http://127.0.0.1:7842/frameworks/llama.cpp
```

## 4. Framework Lifecycle

### `POST /frameworks/<framework>/start`

Start a framework.

```bash
curl -X POST http://127.0.0.1:7842/frameworks/ollama/start
curl -X POST http://127.0.0.1:7842/frameworks/llama.cpp/start
```

Notes:

- Starting `llama.cpp` requires a default model/profile to already be configured.
- `model-ctrl` enforces framework exclusivity, so starting one framework may stop another.

### `POST /frameworks/<framework>/stop`

Stop a framework.

```bash
curl -X POST http://127.0.0.1:7842/frameworks/ollama/stop
curl -X POST http://127.0.0.1:7842/frameworks/llama.cpp/stop
```

### `POST /frameworks/<framework>/restart`

Restart a framework.

```bash
curl -X POST http://127.0.0.1:7842/frameworks/ollama/restart
curl -X POST http://127.0.0.1:7842/frameworks/llama.cpp/restart
```

## 5. Framework Models

### `GET /frameworks/<framework>/models`

List all models known to a framework.

```bash
curl http://127.0.0.1:7842/frameworks/ollama/models
curl http://127.0.0.1:7842/frameworks/llama.cpp/models
```

### `GET /frameworks/llama.cpp/models/<model>`

Get a specific `llama.cpp` model and its instance/config info.

```bash
curl "http://127.0.0.1:7842/frameworks/llama.cpp/models/Qwen3.gguf"
```

### `GET /frameworks/llama.cpp/models/<model>?profile=<profile>`

Read a `llama.cpp` model together with a specific profile selection.

```bash
curl "http://127.0.0.1:7842/frameworks/llama.cpp/models/Qwen3.gguf?profile=general"
```

Response includes:

- model metadata
- model instance metadata
- full run config
- `selected_profile`

### `POST /frameworks/llama.cpp/start-model`

Set the selected `llama.cpp` model as default and restart the service target.

Request body:

```json
{
  "model": "Qwen3.gguf"
}
```

Example:

```bash
curl -X POST http://127.0.0.1:7842/frameworks/llama.cpp/start-model \
  -H "Content-Type: application/json" \
  -d '{"model":"Qwen3.gguf"}'
```

## 6. Ollama Model Operations

### `POST /frameworks/ollama/pull`

Pull a model through `ollama pull`.

Request body:

```json
{
  "model": "qwen2.5:7b"
}
```

Example:

```bash
curl -X POST http://127.0.0.1:7842/frameworks/ollama/pull \
  -H "Content-Type: application/json" \
  -d '{"model":"qwen2.5:7b"}'
```

### `DELETE /frameworks/<framework>/models/<model>`

Delete a model.

Examples:

```bash
curl -X DELETE http://127.0.0.1:7842/frameworks/ollama/models/qwen2.5:7b
curl -X DELETE http://127.0.0.1:7842/frameworks/llama.cpp/models/Qwen3.gguf
```

## 7. llama.cpp Profiles

### `GET /models/<model>/profiles`

Read all profiles for a specific `llama.cpp` model.

```bash
curl http://127.0.0.1:7842/models/Qwen3.gguf/profiles
```

### `POST /models/<model>/profiles`

Create or update one profile.

Request body:

```json
{
  "name": "general",
  "context_size": 8192,
  "max_tokens": 2048,
  "gpu_layers": 60,
  "temp": 0.7,
  "top_p": 0.95,
  "top_k": 40,
  "min_p": 0.05,
  "repeat_penalty": 1.05
}
```

Example:

```bash
curl -X POST http://127.0.0.1:7842/models/Qwen3.gguf/profiles \
  -H "Content-Type: application/json" \
  -d '{
    "name":"general",
    "context_size":8192,
    "max_tokens":2048,
    "gpu_layers":60,
    "temp":0.7,
    "top_p":0.95,
    "top_k":40,
    "min_p":0.05,
    "repeat_penalty":1.05
  }'
```

### `DELETE /models/<model>/profiles/<profile>`

Delete one profile.

```bash
curl -X DELETE http://127.0.0.1:7842/models/Qwen3.gguf/profiles/general
```

### `PUT /models/<model>/default-profile`

Set the default profile.

Request body:

```json
{
  "profile": "general"
}
```

Example:

```bash
curl -X PUT http://127.0.0.1:7842/models/Qwen3.gguf/default-profile \
  -H "Content-Type: application/json" \
  -d '{"profile":"general"}'
```

### `PUT /models/<model>/extra-args`

Set model-level extra CLI flags.

Request body:

```json
{
  "extra_args": ["--jinja"]
}
```

Example:

```bash
curl -X PUT http://127.0.0.1:7842/models/Qwen3.gguf/extra-args \
  -H "Content-Type: application/json" \
  -d '{"extra_args":["--jinja"]}'
```

### `POST /models/<model>/test`

Test a model with a specific profile.

Request body:

```json
{
  "profile_name": "general",
  "model_path": "/root/models/gguf/Qwen3/Qwen3.gguf"
}
```

Example:

```bash
curl -X POST http://127.0.0.1:7842/models/Qwen3.gguf/test \
  -H "Content-Type: application/json" \
  -d '{
    "profile_name":"general",
    "model_path":"/root/models/gguf/Qwen3/Qwen3.gguf"
  }'
```

## 8. Config API

### `GET /config`

Read saved directories, ports, defaults, and API port.

```bash
curl http://127.0.0.1:7842/config
```

### `PUT /config/port/<framework>`

Change a framework port.

```bash
curl -X PUT http://127.0.0.1:7842/config/port/ollama \
  -H "Content-Type: application/json" \
  -d '{"port":11435}'
```

```bash
curl -X PUT http://127.0.0.1:7842/config/port/llama.cpp \
  -H "Content-Type: application/json" \
  -d '{"port":8081}'
```

### `PUT /config/model-dir/<framework>`

Change model directory.

Request body:

```json
{
  "new_dir": "/root/models/new-dir",
  "move_existing": true
}
```

Example:

```bash
curl -X PUT http://127.0.0.1:7842/config/model-dir/llama.cpp \
  -H "Content-Type: application/json" \
  -d '{"new_dir":"/root/models/gguf-new","move_existing":true}'
```

### `PUT /config/default/llama.cpp`

Set the default `llama.cpp` model.

```bash
curl -X PUT http://127.0.0.1:7842/config/default/llama.cpp \
  -H "Content-Type: application/json" \
  -d '{"model":"Qwen3.gguf"}'
```

### `PUT /config/api-port`

Change API server port.

```bash
curl -X PUT http://127.0.0.1:7842/config/api-port \
  -H "Content-Type: application/json" \
  -d '{"port":9001}'
```

## 9. Route Summary

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/status` | daemon summary |
| `GET` | `/resources` | hardware summary |
| `GET` | `/service` | `model-ctrl.service` status |
| `POST` | `/service/install` | install + enable service |
| `POST` | `/service/uninstall` | uninstall service |
| `POST` | `/service/start` | start service |
| `POST` | `/service/stop` | stop service |
| `POST` | `/service/restart` | restart service |
| `GET` | `/frameworks` | all frameworks |
| `GET` | `/frameworks/<framework>` | one framework |
| `POST` | `/frameworks/<framework>/start` | start framework |
| `POST` | `/frameworks/<framework>/stop` | stop framework |
| `POST` | `/frameworks/<framework>/restart` | restart framework |
| `GET` | `/frameworks/<framework>/models` | list models |
| `GET` | `/frameworks/llama.cpp/models/<model>` | read one llama.cpp model |
| `POST` | `/frameworks/llama.cpp/start-model` | apply default llama.cpp model |
| `POST` | `/frameworks/ollama/pull` | pull ollama model |
| `DELETE` | `/frameworks/<framework>/models/<model>` | delete model |
| `GET` | `/models/<model>/profiles` | list model profiles |
| `POST` | `/models/<model>/profiles` | create/update profile |
| `DELETE` | `/models/<model>/profiles/<profile>` | delete profile |
| `PUT` | `/models/<model>/default-profile` | set default profile |
| `PUT` | `/models/<model>/extra-args` | set extra args |
| `POST` | `/models/<model>/test` | test model profile |
| `GET` | `/config` | read config |
| `PUT` | `/config/port/<framework>` | set port |
| `PUT` | `/config/model-dir/<framework>` | set model dir |
| `PUT` | `/config/default/llama.cpp` | set default llama.cpp model |
| `PUT` | `/config/api-port` | set API port |

## 10. Notes

- `llama.cpp` profile operations are model-specific.
- `POST /frameworks/llama.cpp/start-model` expects the model to already exist and already have at least one profile.
- Service endpoints operate on the host system and will call `systemctl`.
- For route-level behavior examples, see [`test_api_routes.py`](/root/projects/model-ctrl/tests/test_api_routes.py).
