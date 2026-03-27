from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread

from api.routes import handle_request


class _Handler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        handle_request(self)

    def do_POST(self) -> None:
        handle_request(self)

    def do_PUT(self) -> None:
        handle_request(self)

    def do_DELETE(self) -> None:
        handle_request(self)

    def log_message(self, format: str, *args) -> None:
        return


class ApiServer:
    def __init__(self, model_ctrl, host: str = "127.0.0.1", port: int = 7842) -> None:
        self._server = ThreadingHTTPServer((host, port), _Handler)
        self._server.model_ctrl = model_ctrl
        self._thread: Thread | None = None

    @property
    def port(self) -> int:
        return int(self._server.server_port)

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._thread = Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._server.shutdown()
        self._server.server_close()
