import json
import unittest
from html.parser import HTMLParser

from memroute.report import render


class Inspect(HTMLParser):
    def __init__(self, html):
        super().__init__()
        self.ids = []
        self.urls = []
        self.tags = []
        self.feed(html)

    def handle_starttag(self, tag, attrs):
        self.tags.append(tag)
        for key, value in attrs:
            if key == "id":
                self.ids.append(value)
            if key in ("href", "src") and not value.startswith("#"):
                self.urls.append(value)


def data(html):
    return json.loads(html.split('id="data">')[1].split("</script>")[0])


def trial(method="bm25", text="local evidence"):
    return dict(
        id="001",
        strategy=method,
        question="Who?",
        scenario="revoke",
        gold={},
        visible=[dict(id="e1", text=text)],
        prompt="omitted prompt",
        prediction={},
    )


class DashboardTests(unittest.TestCase):
    def test_self_contained(self):
        html = render({}, [])
        page = Inspect(html)
        self.assertEqual(page.urls, [])
        self.assertEqual(len(set(page.ids)), len(page.ids))
        self.assertTrue({"overview", "policy", "benchmarks", "readers", "traces"} <= set(page.ids))
        self.assertEqual(data(html)["cases"], [])
        self.assertNotIn(".innerHTML", html)

    def test_grouping(self):
        html = render({}, [trial(), trial("router"), trial("adaptive", "changed view")])
        self.assertNotIn("omitted prompt", html)
        sample = data(html)["cases"][0]
        self.assertEqual(len(sample["texts"]), 2)
        trials = sample["trials"]
        self.assertEqual(trials["router"]["ids"], trials["bm25"]["ids"])
        self.assertNotEqual(trials["adaptive"]["ids"], trials["bm25"]["ids"])

    def test_safe_embedded_payload(self):
        payload = '</script><img src="external" onerror="alert(1)"><!--\n\u2028'
        models = [{"name": payload, "judge": {"n_pairs": 3, "completions": ["omitted completion"]}}]
        html = render({}, [trial(text=payload)], {"datasets": {}}, models)
        page = Inspect(html)
        self.assertNotIn("img", page.tags)
        self.assertNotIn("omitted completion", html)
        self.assertEqual(data(html)["models"][0]["name"], payload)
        self.assertEqual(page.tags.count("script"), 2)

    def test_no_invalid_json_numbers(self):
        with self.assertRaises(ValueError):
            render({"config": {"k": float("nan")}}, [])
