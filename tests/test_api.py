"""Offline protocol tests. All HTTP calls use a stub opener."""

import io
import json
import os
import unittest
from unittest.mock import patch
from urllib.error import HTTPError, URLError

from membench import llm


class ReaderTests(unittest.TestCase):
    def setUp(self):
        opener_patch = patch("membench.llm.build_opener")
        self.build = opener_patch.start()
        self.addCleanup(opener_patch.stop)
        self.open = self.build.return_value.open
        env_patch = patch.dict(os.environ, {"MEMBENCH_API_KEY": "test-key"})
        env_patch.start()
        self.addCleanup(env_patch.stop)

    def complete(self, url="https://example.test/v1/", model="test-model", timeout=10):
        return llm.complete(
            [{"role": "user", "content": "my synthetic prompt"}],
            model=model,
            base_url=url,
            timeout=timeout,
        )

    def reply(self, data):
        self.open.return_value = io.BytesIO(json.dumps(data).encode())

    def test_request_and_provider_usage(self):
        self.reply(
            {
                "choices": [{"message": {"content": "raw text"}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 2},
            }
        )
        self.assertEqual(self.complete(), ("raw text", {"input_tokens": 10, "output_tokens": 2}))
        req = self.open.call_args.args[0]
        self.assertEqual(req.full_url, "https://example.test/v1/chat/completions")
        self.assertEqual(req.get_method(), "POST")
        self.assertEqual(req.get_header("Authorization"), "Bearer test-key")
        self.assertEqual(self.open.call_args.kwargs["timeout"], 10)
        self.assertEqual(
            json.loads(req.data),
            {
                "model": "test-model",
                "temperature": 0,
                "messages": [{"role": "user", "content": "my synthetic prompt"}],
            },
        )
        guard = next(h for h in self.build.call_args.args if isinstance(h, llm._NoRedirects))
        self.assertIsNone(guard.redirect_request(req, None, 302, "", {}, "http://other.test/"))

    def test_local_without_key_or_usable_usage(self):
        del os.environ["MEMBENCH_API_KEY"]
        for host, usage in [
            ("127.0.0.1", None),
            ("localhost", {}),
            ("[::1]", {"prompt_tokens": True, "completion_tokens": 9}),
        ]:
            with self.subTest(host=host):
                self.reply({"choices": [{"message": {"content": "{}"}}], "usage": usage})
                self.assertEqual(self.complete("http://" + host + ":8080/v1"), ("{}", None))
                self.assertIsNone(self.open.call_args.args[0].get_header("Authorization"))

    def test_invalid_configuration_stays_offline(self):
        for url in [
            "http://example.test/v1",
            "http://127.0.0.1.example.test/v1",
            "file:///tmp/test",
            "http://localhost@other.test/v1",
            "https://user:password@example.test",
            "https://example.test?key=test-key",
            "http://[::1",
            "http://localhost:99999",
            "https://example.test\n",
        ]:
            with self.subTest(url=url), self.assertRaises(ValueError):
                self.complete(url)
        with self.assertRaises(ValueError):
            self.complete(model=" ")
        with self.assertRaises(ValueError):
            self.complete(timeout=0)
        self.open.assert_not_called()

    def test_sanitized_errors(self):
        for error in [
            HTTPError("test-key", 401, "test-key", {}, io.BytesIO(b"test-key")),
            URLError("test-key"),
            TimeoutError("test-key"),
        ]:
            with self.subTest(error=type(error).__name__), self.assertRaises(RuntimeError) as ctx:
                self.open.side_effect = error
                self.complete()
            self.assertNotIn("test-key", str(ctx.exception))
        self.open.side_effect = None
        for body in [
            b"test-key",
            b"[]",
            b'{"choices":[]}',
            b'{"choices":[{"message":{"content":null}}]}',
        ]:
            self.open.return_value = io.BytesIO(body)
            with self.assertRaises(RuntimeError) as ctx:
                self.complete()
            self.assertNotIn("test-key", str(ctx.exception))


class PredictionTests(unittest.TestCase):
    def test_accepts_plain_or_fenced_json(self):
        obj = {
            "owner": {"value": "Blair", "evidence": "e001"},
            "venue": {"value": None, "evidence": "e003"},
            "budget": {"value": None, "evidence": None},
        }
        text = json.dumps(obj)
        for content in [text, "```JSON\n" + text + "\n```", "```\r\n" + text + "\r\n```"]:
            self.assertEqual(llm.parse_prediction(content, list(obj)), obj)

    def test_rejects_invalid_outputs(self):
        for text in [
            None,
            "",
            "[]",
            "null",
            "{}",
            "extra\n{}",
            '{"other":{}}',
            '{"owner":null}',
            '{"owner":{"value":null}}',
            '{"owner":{"value":null,"evidence":null},"extra":null}',
            '{"owner":{"value":"Blair","evidence":null,"confidence":1}}',
            '{"owner":{"value":"Blair","evidence":[]}}',
            '{"owner":{"value":"Blair","evidence":""}}',
            '{"owner":{"value":"   ","evidence":null}}',
            '{"owner":{"value":17,"evidence":null}}',
            '{"owner":{"value":"A","value":"B","evidence":null}}',
            '{"owner":{},"owner":{"value":"B","evidence":null}}',
        ]:
            with self.subTest(text=text), self.assertRaises(ValueError):
                llm.parse_prediction(text, ["owner"])


if __name__ == "__main__":
    unittest.main()
