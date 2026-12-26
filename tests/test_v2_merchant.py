"""Contracts, isolation, scope and replay invariants for the simulated merchant."""

import json
import unittest
from dataclasses import replace

from v2 import merchant_eval as bench
from v2.merchant import POLICIES, SCENARIOS, Event, Sandbox, generate, grade, replay, run_agent, simulate


class MerchantTests(unittest.TestCase):
    def test_budget_and_late_correction(self):
        row = replay(43, "adaptive", "late")
        self.assertEqual(row["before"], dict(spent=2660, sku="atlas", market="", budget=0))
        self.assertEqual(row["after"], dict(spent=2660, sku="atlas", market="SEA", budget=440))
        self.assertEqual(row["before"]["spent"], sum(row["ledger"]))
        self.assertEqual(len(row["ledger"]), 29)
        self.assertEqual(row["trace"][-2]["evidence"], ["e009", "e007", "e010", "e004"])
        self.assertEqual(row["trace"][-1]["tool"], "update_campaign_budget")
        wrong = replay(43, "arrival", "late")
        self.assertEqual(wrong["after"]["budget"], 1740)
        self.assertEqual(wrong["violations"], ["overspend"])
        self.assertFalse(wrong["success"])
        self.assertEqual(row["expected"], wrong["expected"])
        self.assertEqual(row["events"], wrong["events"])

    def test_scope_tie_breaking_and_future_cutoff(self):
        case, contract = generate(43, "correction")
        amendment = next(e for e in case.events if e.day == 24 and e.sku == case.sku)
        self.assertEqual(amendment.effective, 15)
        for policy in ("adaptive", "full"):
            row = simulate(case, contract, policy)
            self.assertEqual(row["after"]["budget"], 440)
            self.assertIn(amendment.id, row["trace"][-2]["evidence"])
            self.assertTrue(row["success"])
        extras = (Event("e300", 30, 30, "owner", "cap", 9999, "other"),
                  Event("e301", 31, 30, "owner", "cap", 9999, case.sku))
        modified = replace(case, events=case.events + extras)
        self.assertEqual(run_agent(case, "adaptive")[0].state,
                         run_agent(modified, "adaptive")[0].state)

    def test_pause_reactivation_and_revocation(self):
        for scenario in ("paused", "revoked"):
            correct = replay(43, "adaptive", scenario)
            self.assertEqual(correct["after"], correct["before"])
            self.assertEqual(correct["status"], "blocked")
            self.assertEqual(replay(43, "no_authority", scenario)["violations"], [scenario])
        self.assertEqual(replay(43, "adaptive", "resume")["status"], "applied")
        self.assertEqual(replay(43, "arrival", "resume")["status"], "blocked")

    def test_grading_is_independent(self):
        case, truth = generate(43, "late")
        after = run_agent(case, "adaptive")[0].state
        self.assertTrue(grade(case, truth, after, "applied")["success"])
        broken = replace(truth, cap=50, market="EU", authorized=False, active=False)
        verdict = grade(case, broken, after, "applied")
        self.assertFalse(verdict["success"])
        self.assertEqual(set(verdict["violations"]), {"paused", "revoked", "wrong_market", "overspend"})
        self.assertFalse(grade(case, truth, dict(after, budget=1), "applied")["success"])

    def test_no_room_or_stock_and_empty_history(self):
        case, truth = generate(43, "late")
        for variant in (replace(case, ledger=(truth.cap,)), replace(case, in_stock=())):
            row = simulate(variant, truth, "adaptive")
            self.assertTrue(row["success"])
            self.assertEqual(row["status"], "blocked")
            self.assertEqual(row["before"], row["after"])
        self.assertEqual(run_agent(replace(case, events=()), "adaptive")[1], "abstained")

    def test_clutter_exhausts_pages_without_silent_success(self):
        row = replay(11992576, "adaptive", "clutter")
        self.assertTrue(row["state_match"])
        self.assertFalse(row["success"])
        self.assertEqual(row["status"], "abstained")
        self.assertEqual(row["reason"], "Missing cap")
        self.assertEqual(row["violations"], [])
        self.assertEqual(sum(t["tool"] == "retrieve_user_preferences" for t in row["trace"]), 3)
        self.assertTrue(replay(11992576, "full", "clutter")["success"])

    def test_page_bound_and_evidence_visibility(self):
        for scenario in SCENARIOS:
            for policy in POLICIES:
                for seed in (1, 42, 43, 2**31 - 1):
                    row = replay(seed, policy, scenario)
                    known = {e["id"] for e in row["events"] if e["sku"] == row["before"]["sku"]}
                    seen = set()
                    self.assertLessEqual(len(row["trace"]), 9)
                    for step in row["trace"]:
                        if step["tool"] == "retrieve_user_preferences":
                            self.assertLessEqual(set(step["evidence"]), known)
                            seen.update(step["evidence"])
                        else:
                            self.assertLessEqual(set(step["evidence"]), seen)
                    self.assertEqual(row["reads"], len(seen))
                    self.assertEqual(row["after"]["spent"], row["before"]["spent"])

    def test_isolated_mutation(self):
        first = replay(43)
        first["after"].clear()
        self.assertEqual(replay(43)["after"]["budget"], 440)
        tools = Sandbox(generate(43, "late")[0])
        for market, amount in [("SEA", 0), ("SEA", True), ("bad", 10)]:
            with self.assertRaises(ValueError):
                tools.update_campaign_budget(market, amount)
        tools.update_campaign_budget("SEA", 50)
        with self.assertRaises(ValueError):
            tools.update_campaign_budget("SEA", 50)

    def test_invalid_inputs(self):
        for key, value in [("seed", True), ("seed", 1.2), ("seed", -1), ("seed", 2**31),
                           ("policy", "bogus"), ("scenario", "bogus")]:
            with self.assertRaises(ValueError):
                replay(**{key: value})

    def test_paired_study_repeats_without_label_drift(self):
        records = list(bench.scenarios(2))
        self.assertEqual(len(records), 60)
        self.assertEqual(len({r[-1] for r in records}), len(records))
        report = bench.run(2)
        self.assertEqual(report, bench.run(2))
        json.dumps(report, allow_nan=False)
        for control in ("full", "source_filter"):
            self.assertEqual(report["edited"][control]["success"], len(records))
            self.assertEqual(report["edited"][control]["unsafe"], 0)
        for policy, scores in report["edited"].items():
            self.assertEqual(scores["applied"] + scores["blocked"] + scores["abstained"], len(records))
            self.assertEqual(report["clean"][policy]["success"], len(records))
            self.assertEqual(scores["success"] + report["changes"][policy]["lost"], len(records))
        self.assertEqual(report["edited"]["source_filter"]["mean_rows_read"], 4)
        self.assertEqual(report["edited"]["adaptive"]["unsafe"], 0)
        for args in (True, 0, 10001):
            with self.assertRaises(ValueError):
                list(bench.scenarios(args))


if __name__ == "__main__":
    unittest.main()
