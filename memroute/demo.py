"""Loopback-only playground. Run with python -m memroute.demo."""

import argparse
import json
import threading
from http.server import BaseHTTPRequestHandler
from pathlib import Path

from .memory import consolidate
from .policy import Archive, apply
from .router import Policy
from .search import Search
from .ui import PLAY_LINK, frame

MAX_BYTES = 24576
NEURAL = ("hybrid", "dense", "rerank")
METHODS = ("router", "bm25", "adaptive", "no_versions", "full", "none")
ROOT = Path(__file__).resolve().parents[1]


def text(value, limit=240, optional=False):
    if (
        not isinstance(value, str)
        or len(value) > limit
        or (not optional and not value.strip())
        or not value.isprintable()
    ):
        raise ValueError("Provide a single line of printable text per field.")
    return value.strip()


def compare(payload, engine, router):
    """The browser supplies strings only. Construct fresh event IDs on each evaluation."""
    if not isinstance(payload, dict) or set(payload) != {"history", "question", "context", "method"}:
        raise ValueError("Expected history, question, context and method.")
    history = payload["history"]
    if not isinstance(history, list) or not 1 <= len(history) <= 32:
        raise ValueError("Use 1–32 history lines.")
    events = [{"id": f"e{i:03d}", "text": text(t)} for i, t in enumerate(history, 1)]
    question = text(payload["question"], 180)
    inline = text(payload["context"], optional=True)
    context = [{"id": "now", "text": inline}] if inline else []
    method = payload["method"]
    methods = METHODS + (NEURAL if engine.mode == "neural" else ())
    if method not in methods or method == "router":
        raise ValueError("Choose an available comparison method.")
    archive = Archive.build(events)
    active, log = consolidate(events, question)
    kept = {row["id"] for row in active}
    timeline = [dict(row, **event, active=row["id"] in kept) for row, event in zip(events, log)]
    if inline:
        timeline.append(dict(context[0], op="NOW", reason="inline_context", active=True))
    results = []
    for name in ("router", method):
        outcome = apply(name, archive, question, context, engine, router)
        results.append(
            {
                "method": name,
                "action": outcome["action"],
                "rank": outcome["ranked_ids"],
                "visible": [r["id"] for r in outcome["visible"]],
                **outcome["prediction"],
            }
        )
    return {"timeline": timeline, "results": results, "mode": engine.mode}


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass

    def setup(self):
        super().setup()
        self.connection.settimeout(8)

    def respond(self, status, payload, html=False):
        body = payload if html else json.dumps(payload, allow_nan=False).encode()
        self.send_response(status)
        kind = "text/html" if html else "application/json"
        self.send_header("Content-Type", kind + "; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; "
            "connect-src 'self'; base-uri 'none'; frame-ancestors 'none'; form-action 'none'",
        )
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.end_headers()
        self.wfile.write(body)

    def accepts_host(self):
        return self.headers.get_all("Host") == [f"127.0.0.1:{self.server.server_port}"]

    def do_GET(self):
        if not self.accepts_host():
            return self.respond(403, {"error": "Invalid host"})
        if self.path == "/report" and getattr(self.server, "report", None):
            return self.respond(200, self.server.report, True)
        if self.path != "/":
            return self.respond(404, {"error": "Unknown page"})
        return self.respond(200, self.server.page, True)

    def do_POST(self):
        if self.path != "/compare":
            return self.respond(404, {"error": "Unknown route"})
        if not self.accepts_host() or self.headers.get_all("Origin") != [
            "http://" + self.headers["Host"]
        ]:
            return self.respond(403, {"error": "Origin rejected"})
        if self.headers.get_content_type() != "application/json" or "Transfer-Encoding" in self.headers:
            return self.respond(415, {"error": "Expected JSON"})
        lengths = self.headers.get_all("Content-Length") or []
        if (
            len(lengths) != 1
            or not lengths[0].isascii()
            or not lengths[0].isdigit()
            or len(lengths[0]) > 6
        ):
            return self.respond(400, {"error": "Invalid length"})
        size = int(lengths[0])
        if size > MAX_BYTES:
            return self.respond(413, {"error": "Request too large"})
        try:
            payload = json.loads(self.rfile.read(size).decode("utf-8"))
            with self.server.lock:
                result = compare(payload, self.server.engine, self.server.router)
        except (ValueError, RecursionError):
            return self.respond(
                400,
                {
                    "error": "Use 1–32 history lines, up to 240 characters each. Check your question and comparison."
                },
            )
        except Exception:
            return self.respond(500, {"error": "Search failed. Check the local model files."})
        return self.respond(200, result)


def load_pages(mode, report):
    """Only expose the prebuilt offline report alongside the interactive demo."""
    page = Path(__file__).with_suffix(".html").read_text(encoding="utf8")
    saved = None
    if report.is_file():
        html = report.read_text(encoding="utf8")
        nav = '<nav aria-label="Workspace">'
        saved = (
            html.replace(nav, nav + PLAY_LINK, 1)
            .replace("Offline report", "Saved run", 1)
            .encode("utf8")
        )
    demo = frame(page, playground=True, report_available=saved is not None)
    return demo.replace("__MODE__", mode).encode("utf8"), saved


def main():
    from http.server import ThreadingHTTPServer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--mode", choices=("neural", "lexical"), default="neural")
    parser.add_argument("--router", type=Path, default=ROOT / "results/stress/query_only.json")
    parser.add_argument("--models", type=Path, default=ROOT / ".cache/models")
    args = parser.parse_args()
    spec = json.loads(args.router.read_text(encoding="utf8"))
    if ("cross3" in spec["actions"]) != (args.mode == "neural"):
        parser.error("Use a router trained with the selected retrieval mode.")
    engine = Search(mode=args.mode, cache_dir=args.models, persistent=False)
    try:
        with ThreadingHTTPServer(("127.0.0.1", args.port), Handler) as server:
            server.engine, server.router, server.lock = engine, Policy(spec), threading.Lock()
            server.page, server.report = load_pages(args.mode, ROOT / "results/report.html")
            print(f"Open http://127.0.0.1:{server.server_port}/   Ctrl+C to stop", flush=True)
            server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        engine.close()


if __name__ == "__main__":
    main()
