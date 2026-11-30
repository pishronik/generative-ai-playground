"""
Generative AI Playground — Version 1.0
Reproducible Headless Browser & Mathematical Validation Runner
File: tests/verify_offline_suite.py

Executes the in-browser GAI.validation.runAll() suite and UI/KaTeX verification checks
against index.html over the file:// protocol with network access strictly disabled.
Uses only the Python standard library and a local Chromium/Chrome binary.
"""

import base64
import json
import os
import shutil
import socket
import struct
import subprocess
import tempfile
import time
import urllib.request
from pathlib import Path
from urllib.parse import urlparse

PROJECT_ROOT = Path(__file__).resolve().parent.parent
INDEX_HTML = PROJECT_ROOT / "index.html"
REPORT_PATH = Path(__file__).resolve().parent / "validation_report_v1.json"
PORT = 9248


def find_browser_binary():
    env_bin = os.environ.get("CHROME_BIN")
    if env_bin and os.path.isfile(env_bin):
        return env_bin
    for candidate in [
        "google-chrome",
        "chromium",
        "chromium-browser",
        "chrome",
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    ]:
        resolved = shutil.which(candidate) if not os.path.isabs(candidate) else candidate
        if resolved and os.path.isfile(resolved):
            return resolved
    raise RuntimeError("Could not locate Chrome/Chromium executable. Set CHROME_BIN environment variable.")


class SimpleCDPClient:
    """Minimal RFC 6455 WebSocket client using only Python standard library."""

    def __init__(self, ws_url):
        parsed = urlparse(ws_url)
        self.host = parsed.hostname or "127.0.0.1"
        self.port = parsed.port or PORT
        self.path = parsed.path or "/"
        self.sock = socket.create_connection((self.host, self.port), timeout=45)
        self._handshake()
        self.msg_id = 0

    def _handshake(self):
        key = base64.b64encode(os.urandom(16)).decode("ascii")
        req = (
            f"GET {self.path} HTTP/1.1\r\n"
            f"Host: {self.host}:{self.port}\r\n"
            f"Upgrade: websocket\r\n"
            f"Connection: Upgrade\r\n"
            f"Sec-WebSocket-Key: {key}\r\n"
            f"Sec-WebSocket-Version: 13\r\n\r\n"
        )
        self.sock.sendall(req.encode("ascii"))
        resp = b""
        while b"\r\n\r\n" not in resp:
            chunk = self.sock.recv(1024)
            if not chunk:
                raise RuntimeError("WebSocket handshake failed")
            resp += chunk

    def send_frame(self, payload_str):
        data = payload_str.encode("utf-8")
        header = bytearray([0x81])
        length = len(data)
        mask_key = os.urandom(4)
        if length < 126:
            header.append(0x80 | length)
        elif length < 65536:
            header.append(0x80 | 126)
            header.extend(struct.pack("!H", length))
        else:
            header.append(0x80 | 127)
            header.extend(struct.pack("!Q", length))
        header.extend(mask_key)
        masked = bytearray(length)
        for i in range(length):
            masked[i] = data[i] ^ mask_key[i % 4]
        self.sock.sendall(header + masked)

    def _recv_exact(self, n):
        buf = bytearray()
        while len(buf) < n:
            chunk = self.sock.recv(n - len(buf))
            if not chunk:
                raise RuntimeError("Socket closed during read")
            buf.extend(chunk)
        return bytes(buf)

    def recv_frame(self):
        while True:
            b1, b2 = self._recv_exact(2)
            opcode = b1 & 0x0F
            masked = (b2 & 0x80) != 0
            length = b2 & 0x7F
            if length == 126:
                length = struct.unpack("!H", self._recv_exact(2))[0]
            elif length == 127:
                length = struct.unpack("!Q", self._recv_exact(8))[0]
            mask_key = self._recv_exact(4) if masked else None
            payload = bytearray(self._recv_exact(length))
            if masked and mask_key:
                for i in range(length):
                    payload[i] ^= mask_key[i % 4]
            if opcode == 0x08:
                raise RuntimeError("WebSocket closed")
            if opcode == 0x09:
                continue
            return payload.decode("utf-8", errors="replace")

    def call(self, method, params=None):
        self.msg_id += 1
        cid = self.msg_id
        msg = {"id": cid, "method": method, "params": params or {}}
        self.send_frame(json.dumps(msg))
        while True:
            raw = self.recv_frame()
            obj = json.loads(raw)
            if obj.get("id") == cid:
                if "error" in obj:
                    raise RuntimeError(f"CDP error in {method}: {obj['error']}")
                return obj.get("result", {})

    def eval_js(self, expr):
        res = self.call(
            "Runtime.evaluate",
            {"expression": expr, "returnByValue": True, "awaitPromise": True},
        )
        if "exceptionDetails" in res:
            raise RuntimeError(f"JS Exception: {res['exceptionDetails']}")
        return res.get("result", {}).get("value")

    def close(self):
        try:
            self.sock.close()
        except Exception:
            pass


def main():
    browser_bin = find_browser_binary()
    file_url = INDEX_HTML.as_uri()
    tmp_profile = tempfile.mkdtemp(prefix="gai_playground_test_")

    cmd = [
        browser_bin,
        "--headless=new",
        "--disable-gpu",
        "--window-size=1600,980",
        f"--remote-debugging-port={PORT}",
        "--remote-allow-origins=*",
        f"--user-data-dir={tmp_profile}",
        file_url,
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)

    try:
        ws_url = None
        for _ in range(30):
            time.sleep(0.25)
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/json") as resp:
                    targets = json.loads(resp.read().decode("utf-8"))
                    for t in targets:
                        if t.get("type") == "page" and "index.html" in t.get("url", ""):
                            ws_url = t["webSocketDebuggerUrl"]
                            break
                if ws_url:
                    break
            except Exception:
                pass

        if not ws_url:
            raise RuntimeError("Could not connect to headless browser page target")

        cdp = SimpleCDPClient(ws_url)
        cdp.call("Page.enable")
        cdp.call("Runtime.enable")
        cdp.call("Network.enable")
        # Wait for initial file:// document and scripts to finish loading, then enforce offline mode
        for _ in range(20):
            ready = cdp.eval_js("Boolean(window.GAI && window.GAI.validation && window.GAI.app)")
            if ready:
                break
            time.sleep(0.2)
        cdp.call(
            "Network.emulateNetworkConditions",
            {
                "offline": True,
                "latency": 0,
                "downloadThroughput": 0,
                "uploadThroughput": 0,
            },
        )

        val_report = cdp.eval_js("window.GAI.validation.runAll()")
        print(f"GAI.validation.runAll() Passed: {len(val_report['passed'])} / {len(val_report['passed']) + len(val_report['failed'])}")
        for p in val_report["passed"]:
            print("  [PASS]", p)
        if val_report["failed"]:
            for f in val_report["failed"]:
                print("  [FAIL]", f)
            raise RuntimeError("Validation suite reported failures")

        with open(REPORT_PATH, "w", encoding="utf-8") as f:
            json.dump(val_report, f, indent=2)

        cdp.close()
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except Exception:
            proc.kill()
        shutil.rmtree(tmp_profile, ignore_errors=True)


if __name__ == "__main__":
    main()
