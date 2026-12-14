# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 AInvirion - Xpertians

"""A one-route broker for ``test_live.py``, run as its own process: the only holder of the test key.

It does what the platform's broker does for a provider route, and nothing more: it accepts a request
carrying the run's broker token, replaces that token with the provider key, sends the request to the
provider, and streams the answer back. The key is read from ``OAF_LIVE_KEY`` in **this** process's
environment; the engine and the CLI are never given it, which is what the live test checks.

Started as ``python -I live_broker.py <broker token>``; prints the port it listens on.
"""

import http.client
import os
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit

_HOP = {"host", "content-length", "connection", "x-api-key", "authorization", "accept-encoding"}


def main() -> None:
    token = sys.argv[1]
    key = os.environ["OAF_LIVE_KEY"]
    upstream = urlsplit(os.environ.get("OAF_LIVE_UPSTREAM", "https://api.openai.com/v1"))

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args: object) -> None:
            return

        def do_POST(self) -> None:  # noqa: N802 - the stdlib's name
            prefix = "/c/live"
            if self.headers.get("x-api-key") != token or not self.path.startswith(prefix):
                self.send_response(401)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            body = self.rfile.read(int(self.headers.get("Content-Length", "0")))
            headers = {k: v for k, v in self.headers.items() if k.lower() not in _HOP}
            headers["Authorization"] = f"Bearer {key}"
            conn_class = (
                http.client.HTTPSConnection
                if upstream.scheme == "https"
                else http.client.HTTPConnection
            )
            conn = conn_class(upstream.netloc, timeout=600)
            # The provider's own path comes first, as the platform's broker does it.
            path = upstream.path.rstrip("/") + self.path[len(prefix) :]
            conn.request("POST", path, body=body, headers=headers)
            answer = conn.getresponse()
            self.send_response(answer.status)
            for name, value in answer.getheaders():
                if name.lower() not in {"transfer-encoding", "connection", "content-length"}:
                    self.send_header(name, value)
            self.send_header("Transfer-Encoding", "chunked")
            self.send_header("Connection", "close")
            self.end_headers()
            while chunk := answer.read1(65536):
                self.wfile.write(f"{len(chunk):x}\r\n".encode() + chunk + b"\r\n")
                self.wfile.flush()
            self.wfile.write(b"0\r\n\r\n")
            conn.close()

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    print(server.server_address[1], flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
