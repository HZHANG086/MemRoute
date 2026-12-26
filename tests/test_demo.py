"""Exercise the live playground with in-memory HTTP messages only."""

import json
import threading
import unittest
from io import BytesIO
from types import SimpleNamespace

from memroute.demo import MAX_BYTES, ROOT, Handler, compare, load_pages
from memroute.router import Policy
from memroute.search import Search


def preset(i):
    page = (ROOT / "memroute/demo.html").read_text(encoding="utf8")
    entries = json.loads(page.split("const cases=")[1].split(";")[0])
    _, question, history = entries[i]
    return dict(history=history, question=question, context="", method="bm25")


class DemoTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # A tiny transparent policy keeps HTTP tests offline even on a bare Python installation.
        cls.router = Policy(
            {"type": "tree", "features": [], "tree": {"scores": [1]}, "actions": ["top3"]}
        )
        cls.engine = Search(mode="lexical")

    def test_embedded_report_and_demo_links(self):
        page, saved = load_pages("neural", ROOT / "results/report.html")
        self.assertIn(b'href="/report#overview"', page)
        self.assertIn(b'href="/" class="play-link"', saved)
        self.assertIn(b"neural retrieval", page)
        for html in (page, saved):
            self.assertNotIn(b"__COMMON__", html)
            self.assertNotIn(b"__MARK__", html)
            self.assertNotIn(b"__NAV__", html)
        self.assertNotIn(b'href="/"', (ROOT / "results/report.html").read_bytes())

    def test_no_broken_tabs_without_report(self):
        page, saved = load_pages("lexical", ROOT / "missing-report.html")
        self.assertNotIn(b'href="/report', page)
        self.assertIsNone(saved)
        self.assertIn(b"lexical retrieval", page)

    def test_cases(self):
        for i, target in enumerate(("UNKNOWN", "Alder Hall", "Singapore")):
            result = compare(preset(i), self.engine, self.router)
            self.assertEqual(result["results"][0]["answer"], target)
        r = compare(preset(0), self.engine, self.router)
        self.assertEqual(r["results"][0]["evidence"], ["e007"])
        self.assertEqual(r["results"][1]["answer"], "Dana")
        self.assertEqual(r["timeline"][-1]["op"], "DELETE")
        self.assertFalse(r["timeline"][0]["active"])

    def test_query_only_neural(self):
        if not (ROOT / ".cache/models/dense/model.onnx").exists():
            self.skipTest("Optional neural assets not present")
        try:
            engine = Search(mode="neural", cache_dir=ROOT / ".cache/models", persistent=False)
        except ImportError:
            self.skipTest("Optional neural dependencies unavailable")
        spec = json.loads((ROOT / "results/stress/query_only.json").read_text())
        for i, expected in enumerate(("UNKNOWN", "Alder Hall", "Singapore")):
            r = compare(preset(i), engine, Policy(spec))
            self.assertEqual(r["results"][0]["answer"], expected)
        engine.close()

    def test_context_and_limits(self):
        p = dict(preset(0), context="Day 60 · User: For project Rose Park, the owner is Iris.")
        result = compare(p, self.engine, self.router)
        self.assertEqual(result["results"][0]["evidence"], ["now"])
        for change in (
            {"history": []},
            {"history": ["text"] * 33},
            {"method": "dense"},
            {"question": "\n"},
            {"question": "x" * 181},
            {"context": None},
            {"history": ["x" * 241]},
            {"unexpected": True},
        ):
            with self.assertRaises(ValueError):
                compare(dict(p, **change), self.engine, self.router)

    def request(
        self,
        route="/compare",
        origin="http://127.0.0.1:8765",
        host="127.0.0.1:8765",
        size=None,
        content_type="application/json",
    ):
        body = json.dumps(preset(0)).encode()
        headers = (
            f"POST {route} HTTP/1.1\r\nHost: {host}\r\nOrigin: {origin}\r\n"
            f"Content-Type: {content_type}\r\nContent-Length: {size or len(body)}\r\n\r\n"
        )
        output = BytesIO()

        class Stream(Handler):
            def setup(self):
                self.rfile = BytesIO(headers.encode() + body)
                self.wfile = output

            def finish(self):
                pass

        server = SimpleNamespace(
            server_port=8765, lock=threading.Lock(), engine=self.engine, router=self.router
        )
        Stream(None, ("127.0.0.1", 1), server)
        return int(output.getvalue().split()[1])

    def test_http_gate(self):
        self.assertEqual(self.request(), 200)
        self.assertEqual(self.request(route="/../../etc/passwd"), 404)
        self.assertEqual(self.request(host="invalid.local"), 403)
        self.assertEqual(self.request(origin="null"), 403)
        self.assertEqual(self.request(origin="http://localhost:8765"), 403)
        self.assertEqual(self.request(size=MAX_BYTES + 1), 413)
        self.assertEqual(self.request(content_type="text/plain"), 415)
