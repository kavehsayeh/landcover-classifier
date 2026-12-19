import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from landcover.data import download

DATA = bytes(range(256)) * 4000  # ~1 MB


def _serve(honour_range: bool, drop_first: bool):
    state = {"requests": [], "dropped": False}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            rng = self.headers.get("Range")
            state["requests"].append(rng)
            start = int(rng.split("=")[1].rstrip("-")) if rng and honour_range else 0
            body = DATA[start:]
            self.send_response(206 if start else 200)
            if start:  # like the DataStore: open-ended range, Content-Range to the end
                self.send_header("Content-Range", f"bytes {start}-{len(DATA) - 1}/{len(DATA)}")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            if drop_first and not state["dropped"]:
                state["dropped"] = True
                self.wfile.write(body[: len(body) // 3])
                self.wfile.flush()
                self.connection.close()  # cut the stream short
                return
            self.wfile.write(body)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, state


@pytest.fixture(autouse=True)
def fast(monkeypatch):
    monkeypatch.setattr(download, "CHUNK", 4096)
    monkeypatch.setattr(download.time, "sleep", lambda s: None)


def test_resumes_after_dropped_connection(tmp_path):
    server, state = _serve(honour_range=True, drop_first=True)
    url = f"http://127.0.0.1:{server.server_port}/f"
    out = download.download_file(1, tmp_path / "f.zip", len(DATA), url=url)
    server.shutdown()
    assert out.read_bytes() == DATA
    assert state["requests"][0] is None and state["requests"][1].startswith("bytes=")
    assert int(state["requests"][1].split("=")[1].rstrip("-")) > 0


def test_resumes_leftover_part_file(tmp_path):
    (tmp_path / "f.zip.part").write_bytes(DATA[:5000])
    server, state = _serve(honour_range=True, drop_first=False)
    url = f"http://127.0.0.1:{server.server_port}/f"
    out = download.download_file(1, tmp_path / "f.zip", len(DATA), url=url)
    server.shutdown()
    assert out.read_bytes() == DATA
    assert state["requests"] == ["bytes=5000-"]


def test_restarts_when_server_ignores_range(tmp_path):
    (tmp_path / "f.zip.part").write_bytes(b"x" * 5000)
    server, _ = _serve(honour_range=False, drop_first=False)
    url = f"http://127.0.0.1:{server.server_port}/f"
    out = download.download_file(1, tmp_path / "f.zip", len(DATA), url=url)
    server.shutdown()
    assert out.read_bytes() == DATA


def test_skips_complete_file(tmp_path):
    (tmp_path / "f.zip").write_bytes(DATA)
    out = download.download_file(1, tmp_path / "f.zip", len(DATA), url="http://127.0.0.1:9/never")
    assert out.read_bytes() == DATA
