#!/usr/bin/env python3
"""Minimal HTTP CONNECT proxy that always connects upstream over IPv4."""

from __future__ import annotations

import argparse
import select
import socket
import socketserver


class ConnectHandler(socketserver.BaseRequestHandler):
    def handle(self) -> None:
        self.request.settimeout(30)
        header = bytearray()
        while b"\r\n\r\n" not in header and len(header) < 65536:
            chunk = self.request.recv(4096)
            if not chunk:
                return
            header.extend(chunk)
        first = bytes(header).split(b"\r\n", 1)[0].decode("ascii", "replace")
        method, target, _ = first.split(" ", 2)
        if method.upper() != "CONNECT":
            self.request.sendall(b"HTTP/1.1 405 Method Not Allowed\r\n\r\n")
            return
        host, port_text = target.rsplit(":", 1)
        upstream = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        upstream.settimeout(30)
        try:
            addresses = socket.getaddrinfo(
                host, int(port_text), socket.AF_INET, socket.SOCK_STREAM
            )
            last_error: OSError | None = None
            for _, _, _, _, address in addresses:
                try:
                    upstream.connect(address)
                    break
                except OSError as exc:
                    last_error = exc
            else:
                raise last_error or OSError(f"no IPv4 address for {host}")
            self.request.sendall(b"HTTP/1.1 200 Connection Established\r\n\r\n")
            sockets = [self.request, upstream]
            while True:
                readable, _, exceptional = select.select(sockets, [], sockets, 60)
                if exceptional or not readable:
                    return
                for source in readable:
                    data = source.recv(1024 * 1024)
                    if not data:
                        return
                    (upstream if source is self.request else self.request).sendall(data)
        finally:
            upstream.close()


class ThreadingProxy(socketserver.ThreadingTCPServer):
    allow_reuse_address = True
    daemon_threads = True


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18080)
    args = parser.parse_args()
    with ThreadingProxy((args.host, args.port), ConnectHandler) as proxy:
        proxy.serve_forever()


if __name__ == "__main__":
    main()
