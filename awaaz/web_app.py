"""HTTP backend and static server for the awaaz/ui pages."""
# Owner: C
from __future__ import annotations

import argparse
import base64
import io
import json
import mimetypes
import tempfile
import wave
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlparse

import matplotlib.pyplot as plt
import numpy as np

from src import infer

APP_DIR = Path(__file__).resolve().parent
UI_DIR = APP_DIR / "ui"
MAX_BODY_BYTES = 25 * 1024 * 1024
AUDIO_SUFFIXES = {".wav", ".mp3", ".flac", ".m4a", ".ogg"}


def wav_bytes(sample_rate: int, samples) -> bytes:
    """Float waveform -> 16-bit mono PCM WAV bytes (for browser playback)."""
    arr = np.clip(np.asarray(samples, dtype=np.float32).reshape(-1), -1.0, 1.0)
    pcm = (arr * 32767.0).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(int(sample_rate))
        w.writeframes(pcm.tobytes())
    return buf.getvalue()


@contextmanager
def _temp_audio(payload: dict, key: str):
    """Decode a base64 audio field to a temporary file, removed afterwards."""
    raw = payload.get(key)
    if not raw:
        raise ValueError(f"Missing {key} (base64 audio)")
    try:
        data = base64.b64decode(raw, validate=True)
    except Exception as exc:
        raise ValueError(f"{key} is not valid base64") from exc
    suffix = Path(str(payload.get("filename") or "upload.wav")).suffix.lower()
    if suffix not in AUDIO_SUFFIXES:
        suffix = ".wav"
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
    try:
        tmp.write(data)
        tmp.close()
        yield tmp.name
    finally:
        Path(tmp.name).unlink(missing_ok=True)


def health_payload() -> dict:
    return {
        "status": "ok",
        "checkpoint": infer.checkpoint_info(),
        "presets": infer.room_presets(),
    }


def analyse_payload(payload: dict) -> dict:
    """POST /api/analyse: base64 clip -> transcript, gender, style, RT60, warning."""
    with _temp_audio(payload, "audio_b64") as path:
        info, fig = infer.analyse(path)
        plt.close(fig)
    return info


def swap_payload(payload: dict) -> dict:
    """POST /api/swap: clips A and B -> rebuilt WAV (base64) with one factor swapped."""
    factor = str(payload.get("factor", "room")).strip().lower()
    alpha = float(payload.get("alpha", 1.0))
    with _temp_audio(payload, "audio_a_b64") as path_a, _temp_audio(
        payload, "audio_b_b64"
    ) as path_b:
        (sr, wav), fig_before, fig_after = infer.swap_clips(path_a, path_b, factor, alpha)
        plt.close(fig_before)
        plt.close(fig_after)
    return {
        "sample_rate": int(sr),
        "factor": factor,
        "alpha": alpha,
        "audio_b64": base64.b64encode(wav_bytes(sr, wav)).decode("ascii"),
    }


def room_payload(payload: dict) -> dict:
    """POST /api/room: clip + preset -> WAV (base64) convolved with the preset RIR."""
    preset = str(payload.get("preset", "small room"))
    with _temp_audio(payload, "audio_b64") as path:
        sr, wav = infer.change_room(path, preset)
        details = infer.room_preset_details(preset)
    return {
        "sample_rate": int(sr),
        "details": details,
        "audio_b64": base64.b64encode(wav_bytes(sr, wav)).decode("ascii"),
    }


class AwaazHandler(BaseHTTPRequestHandler):
    server_version = "AwaazHTTP/1.0"

    def log_message(self, fmt, *args):  # keep the console quiet unless debugging
        return

    def _send(self, status: int, body: bytes, content_type: str):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _send_json(self, obj, status: int = 200):
        body = json.dumps(obj).encode("utf-8")
        self._send(status, body, "application/json; charset=utf-8")

    def _serve_static(self, path: str):
        rel = path.lstrip("/")
        root = UI_DIR.resolve()
        target = (root / rel).resolve()
        try:
            target.relative_to(root)
        except ValueError:
            return self._send_json({"error": "forbidden"}, 403)
        if target.is_dir():
            target = target / "index.html"
        if not target.is_file():
            return self._send_json({"error": f"not found: {path}"}, 404)
        ctype = mimetypes.guess_type(str(target))[0] or "application/octet-stream"
        if ctype.startswith("text/") or ctype in ("application/javascript", "application/json"):
            ctype += "; charset=utf-8"
        self._send(200, target.read_bytes(), ctype)

    def do_GET(self):
        path = unquote(urlparse(self.path).path)
        if path == "/api/health":
            return self._send_json(health_payload())
        if path == "/api/results":
            return self._send_json(infer.results_payload())
        if path == "/api/presets":
            return self._send_json({"presets": infer.room_presets()})
        if path.startswith("/api/"):
            return self._send_json({"error": "not found"}, 404)
        if path in ("", "/"):
            self.send_response(302)
            self.send_header("Location", "/home/Home.html")
            self.end_headers()
            return
        return self._serve_static(path)

    def do_POST(self):
        path = unquote(urlparse(self.path).path)
        routes = {
            "/api/analyse": analyse_payload,
            "/api/swap": swap_payload,
            "/api/room": room_payload,
        }
        handler = routes.get(path)
        if handler is None:
            return self._send_json({"error": "not found"}, 404)
        try:
            length = int(self.headers.get("Content-Length") or 0)
            if length <= 0 or length > MAX_BODY_BYTES:
                raise ValueError("Request body missing or too large (max 25 MB)")
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
            if not isinstance(payload, dict):
                raise ValueError("JSON body must be an object")
            result = handler(payload)
        except Exception as exc:  # surfaced in the UI status line
            return self._send_json({"error": str(exc)}, 400)
        return self._send_json(result)


def make_server(host: str = "127.0.0.1", port: int = 7861) -> ThreadingHTTPServer:
    return ThreadingHTTPServer((host, port), AwaazHandler)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Serve the Awaaz web UI and JSON API.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7861)
    args = parser.parse_args(argv)
    server = make_server(args.host, args.port)
    host, port = server.server_address[:2]
    print(
        f"Awaaz web UI: http://{host}:{port}/ "
        "(API at /api/health, /api/analyse, /api/swap, /api/room)"
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
