"""Serve the local browser demo and its single-frame prediction endpoint."""

import argparse
import io
import json
import logging
from functools import partial
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.resources import files
from pathlib import Path
from threading import Lock

from PIL import Image
from threadpoolctl import threadpool_limits

from .classification import pixel_hog64_features, pixel_hog64_spacing_features
from .pipeline import GesturePipeline, TRACK_B_MODEL


TRACK_B_MODELS = {
    "baseline": (TRACK_B_MODEL, pixel_hog64_features),
    "mixed": ("track_b_detector_crops/model.joblib", pixel_hog64_features),
    "spacing": ("track_b_detector_crops_spacing/model.joblib", pixel_hog64_spacing_features),
    "spatial": ("track_b_detector_crops_spatial_spacing/model.joblib", partial(pixel_hog64_spacing_features, spatial=True)),
}

MAX_BYTES = 8 * 1024 * 1024
MAX_PIXELS = 4_000_000
ASSETS = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/demo.css": ("demo.css", "text/css; charset=utf-8"),
    "/demo.js": ("demo.js", "text/javascript; charset=utf-8"),
}


def handler(pipeline):
    model_lock = Lock()
    assets = files("hand_gesture_classification").joinpath("demo")

    class DemoHandler(BaseHTTPRequestHandler):
        def setup(self):
            super().setup()
            self.connection.settimeout(15)

        def log_request(self, code="-", size="-"):
            if self.path not in {"/predict", "/predict/live"} or str(code) != "200":
                super().log_request(code, size)

        def send_content(self, status, media_type, content):
            self.send_response(status)
            self.send_header("Content-Type", media_type)
            self.send_header("Content-Length", str(len(content)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(content)

        def json_response(self, status, data):
            self.send_content(status, "application/json", json.dumps(data, allow_nan=False).encode())

        def do_GET(self):
            asset = ASSETS.get(self.path)
            if asset is None:
                self.send_error(HTTPStatus.NOT_FOUND)
                return
            name, content_type = asset
            self.send_content(HTTPStatus.OK, content_type, assets.joinpath(name).read_bytes())

        def do_POST(self):
            if self.path not in {"/predict", "/predict/live"}:
                self.send_error(HTTPStatus.NOT_FOUND)
                return
            origin = self.headers.get("Origin")
            local_origins = {f"http://127.0.0.1:{self.server.server_port}", f"http://localhost:{self.server.server_port}"}
            if origin is not None and origin not in local_origins:
                self.json_response(HTTPStatus.FORBIDDEN, {"error": "Use the demo from its local address."})
                return
            if self.headers.get_content_type() not in {"image/jpeg", "image/png", "image/webp"}:
                self.json_response(HTTPStatus.UNSUPPORTED_MEDIA_TYPE, {"error": "Send a JPEG, PNG, or WebP image."})
                return
            try:
                size = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                size = 0
            if not 0 < size <= MAX_BYTES:
                self.json_response(HTTPStatus.BAD_REQUEST, {"error": "Send an image between 1 byte and 8 MiB."})
                return
            try:
                with Image.open(io.BytesIO(self.rfile.read(size)), formats=("JPEG", "PNG", "WEBP")) as photo:
                    if photo.width * photo.height > MAX_PIXELS:
                        self.json_response(HTTPStatus.BAD_REQUEST, {"error": "Use an image under 4 megapixels."})
                        return
                    photo.load()
                    with model_lock:
                        result = pipeline.predict(photo, camera=self.path == "/predict/live")
            except (OSError, Image.DecompressionBombError):
                self.json_response(HTTPStatus.BAD_REQUEST, {"error": "The image could not be read."})
                return
            except Exception:
                logging.exception("Frame prediction failed")
                self.json_response(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": "Frame prediction failed. Check the server log."})
                return
            self.json_response(HTTPStatus.OK, result)

    return DemoHandler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--classifier", choices=TRACK_B_MODELS, default="spatial",
                        help="Which Track B classifier to use. The default uses position-specific spacing.")
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    if not 0 <= args.port <= 65535:
        parser.error("--port must be from 0 to 65535")
    if args.threads < 1:
        parser.error("--threads must be positive")
    checkpoint, extract = TRACK_B_MODELS[args.classifier]
    track_b_model = args.artifacts / checkpoint
    print(f"Loading Track A and the {args.classifier} Track B classifier ({track_b_model})…", flush=True)
    with threadpool_limits(limits=args.threads):
        try:
            pipeline = GesturePipeline(args.artifacts, track_b_model=track_b_model, track_b_features=extract)
        except FileNotFoundError as error:
            parser.exit(1, f"Missing model artifact: {error.filename or error}\n")
        try:
            server = ThreadingHTTPServer(("127.0.0.1", args.port), handler(pipeline))
        except OSError as error:
            parser.exit(1, f"Cannot start the local demo: {error}\n")
        with server:
            print(f"Gesture demo ready at http://127.0.0.1:{server.server_port}", flush=True)
            try:
                server.serve_forever()
            except KeyboardInterrupt:
                pass


if __name__ == "__main__":
    main()
