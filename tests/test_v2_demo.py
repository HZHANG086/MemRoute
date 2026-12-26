"""Check offline delivery, recorded evidence and the public score extract."""

import json
import unittest
from html.parser import HTMLParser

from tools.v2_demo import ASSET, CASES, METHODS, POLICIES, ROOT, asset_text, campaign_totals, traces


class Assets(HTMLParser):
    def __init__(self):
        super().__init__()
        self.ids, self.assets, self.links, self.sorts, self.labels = [], [], [], [], []
        self.feed((ROOT / "docs/index.html").read_text(encoding="utf-8"))

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if "id" in attrs:
            self.ids.append(attrs["id"])
        if "data-key" in attrs:
            self.sorts.append(attrs["data-key"])
        if tag == "a":
            self.links.append(attrs["href"])
        if tag == "label":
            self.labels.append(attrs["for"])
        if tag in {"img", "script", "link"}:
            self.assets.append(attrs.get("src") or attrs["href"])


def read_asset():
    return json.loads(ASSET.read_text(encoding="utf-8").removeprefix("window.memrouteData=").rstrip(";\n"))


class PagesTests(unittest.TestCase):
    def test_offline_assets_and_controls(self):
        page = Assets()
        self.assertEqual(len(page.ids), len(set(page.ids)))
        self.assertCountEqual(page.labels, ["case", "policy"])
        self.assertCountEqual(page.sorts, ["name", "recall", "all_evidence", "ndcg", "rr", "tokens"])
        self.assertIn("v2-report.pdf", page.links)
        self.assertIn("memroute-demo.mp4", page.links)
        for fragment in (href[1:] for href in page.links if href.startswith("#")):
            self.assertIn(fragment, page.ids)
        resources = set(page.assets)
        self.assertEqual(resources, {"mark.svg", "v2-demo.css", "v2-demo.js", ASSET.name})
        self.assertLess(sum((ASSET.parent / x).stat().st_size for x in resources | {"index.html"}), 500_000)
        self.assertLess(page.assets.index(ASSET.name), page.assets.index("v2-demo.js"))
        script = (ASSET.parent / "v2-demo.js").read_text(encoding="utf-8")
        for prohibited in (".innerHTML", "fetch(", "XMLHttpRequest", "eval("):
            self.assertNotIn(prohibited, script)

    def test_traces_match_simulator_and_link_evidence(self):
        cases = read_asset()["cases"]
        self.assertEqual(cases, traces())
        self.assertCountEqual(cases, CASES)
        for case in cases.values():
            available = {event["id"] for event in case["events"]}
            self.assertCountEqual(case["policies"], POLICIES)
            for run in case["policies"].values():
                for step in run["trace"]:
                    self.assertTrue(set(step["evidence"]) <= available)
        late = cases["late"]["policies"]
        self.assertEqual(late["arrival"]["after"]["budget"] - late["adaptive"]["after"]["budget"], 1300)
        self.assertEqual(late["arrival"]["violations"], ["overspend"])
        clutter = cases["clutter"]["policies"]
        self.assertFalse(clutter["adaptive"]["success"])
        self.assertTrue(clutter["full"]["success"])

    def test_scenario_totals(self):
        batches = read_asset()["batches"]
        self.assertEqual(campaign_totals(), batches)
        for scenario in batches.values():
            for row in scenario.values():
                self.assertEqual(row["n"], 2000)
                self.assertLessEqual(row["success"] + row["abstained"] + row["unsafe"], row["n"])
        self.assertEqual(batches["clutter"]["adaptive"]["abstained"], 807)
        self.assertEqual(batches["late"]["arrival"]["unsafe"], 1839)

    def test_bundled_public_results(self):
        for cohort in read_asset()["datasets"].values():
            self.assertCountEqual(cohort["methods"], METHODS)
            effect = cohort["contrast"]
            self.assertEqual(sum(effect[k] for k in ("wins", "ties", "losses")), cohort["n"])
            delta = cohort["methods"]["rerank_5"]["recall"] - cohort["methods"]["hybrid_5"]["recall"]
            self.assertAlmostEqual(delta, effect["delta_recall"])

    def test_rebuild_is_exact(self):
        self.assertEqual(asset_text(), ASSET.read_text(encoding="utf-8"))
        self.assertEqual({k: v["n"] for k, v in read_asset()["datasets"].items()},
                         {"locomo": 1527, "longmemeval": 470})
