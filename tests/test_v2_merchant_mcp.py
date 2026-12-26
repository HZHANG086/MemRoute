"""Exercise the offline simulator as an MCP client over newline-delimited JSON."""

import io
import json
import subprocess
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

from v2 import merchant_mcp as mcp


def message(method, ident=1, **params):
    frame = {"jsonrpc": "2.0", "method": method, "params": params}
    if ident is not None:
        frame["id"] = ident
    return json.dumps(frame).encode() + b"\n"


def handshake(version="2025-11-25"):
    return message(
        "initialize", 0, protocolVersion=version, capabilities={},
        clientInfo={"name": "test", "version": "1"},
    ) + message("notifications/initialized", None)


def call(name="replay_campaign", ident=1, **args):
    return message("tools/call", ident, name=name, arguments=args)


def exchange(frames):
    sink = io.BytesIO()
    mcp.serve(io.BytesIO(frames), sink)
    return [json.loads(line) for line in sink.getvalue().splitlines()]


class MerchantMCPTests(unittest.TestCase):
    def test_negotiate_and_discover(self):
        for version in (*mcp.VERSIONS, "unsupported"):
            packet = handshake(version) + message("tools/list") + message("ping", "z")
            init, listing, pong = exchange(packet)
            expected = version if version in mcp.VERSIONS else mcp.VERSIONS[0]
            self.assertEqual(init["result"]["protocolVersion"], expected)
            tools = {t["name"]: t["inputSchema"] for t in listing["result"]["tools"]}
            self.assertEqual(set(tools), {"replay_campaign", "inspect_campaign"})
            self.assertFalse(tools["replay_campaign"]["additionalProperties"])
            self.assertIn("policy", tools["replay_campaign"]["properties"])
            self.assertNotIn("policy", tools["inspect_campaign"]["properties"])
            self.assertEqual(pong, {"jsonrpc": "2.0", "id": "z", "result": {}})

    def test_handshake_order_notifications_and_isolation(self):
        initialize = handshake().splitlines(keepends=True)[0]
        frames = call() + initialize + call() + handshake() + call(ident=None)
        with patch.object(mcp, "replay") as fake:
            early, _, not_ready, duplicate = exchange(frames)
            self.assertEqual(early["error"]["code"], -32002)
            self.assertEqual(not_ready["error"]["code"], -32002)
            self.assertEqual(duplicate["error"]["code"], -32600)
            self.assertEqual(exchange(call())[0]["error"]["code"], -32002)
            fake.assert_not_called()

    def test_invalid_arguments_never_reach_replay(self):
        bad = [call(seed=value) for value in (True, False, -1, 2**31, 1.1, "3", None, [])]
        bad.extend([
            call(policy="unknown"), call(policy={}), call(scenario=["late"]),
            call("inspect_campaign", policy="full"), call(path="unrequested"),
        ])
        with patch.object(mcp, "replay") as fake:
            replies = exchange(handshake() + b"".join(bad))[1:]
            self.assertEqual(len(replies), len(bad))
            self.assertTrue(all(row["result"]["isError"] for row in replies))
            fake.assert_not_called()

    def test_error_envelopes_and_framing_recovery(self):
        invalid = (
            b"\xff\n"
            b'{"method":"ping","method":"ping"}\n'
            b'{"id":NaN}\n'
            + b"[" * 2000 + b"\n"
            + b" " * (2 * mcp.MAX_LINE) + message("ping")
            + b"[]\n" + message("ping", False)
            + call("external_action") + message("tools/call", name="replay_campaign", arguments=[])
            + message("unknown")
        )
        replies = exchange(handshake() + invalid + message("ping", 22))
        self.assertEqual(
            [r["error"]["code"] for r in replies[1:-1]],
            [-32700] * 4 + [-32600] * 3 + [-32602] * 2 + [-32601],
        )
        self.assertEqual(replies[-1], {"jsonrpc": "2.0", "id": 22, "result": {}})

    def test_internal_errors_are_sanitized(self):
        with patch.object(mcp, "replay", side_effect=RuntimeError("internal detail")):
            reply = exchange(handshake() + call())[1]
        self.assertEqual(reply["error"]["code"], -32603)
        self.assertNotIn("internal detail", json.dumps(reply))

    def test_inspection_allowlists_nested_fields(self):
        record = {
            "seed": 0, "day": 30, "expected": "private", "ledger": [8], "in_stock": ["SG"],
            "before": {"budget": 41, "spent": 8, "market": "SG", "sku": "J4", "tag": "private"},
            "events": [dict.fromkeys(mcp.EVENT_KEYS, "visible") | {"label": "private"}],
        }
        with patch.object(mcp, "replay", return_value=record) as fake:
            reply = exchange(handshake() + call("inspect_campaign", seed=0, scenario="resume"))[1]
        fake.assert_called_once_with(seed=0, scenario="resume")
        self.assertFalse(reply["result"]["isError"])
        self.assertNotIn("private", json.dumps(reply))

    def test_process_roundtrip_inspection_and_stateless_replay(self):
        packet = handshake() + call("inspect_campaign") + call() + call(seed=2**31 - 1) + call()
        run = subprocess.run(
            [sys.executable, "-m", "v2.merchant_mcp"], input=packet, capture_output=True,
            cwd=Path(__file__).resolve().parents[1], timeout=10, check=True,
        )
        self.assertEqual(run.stderr, b"")
        _, inspect, first, another, repeat = map(json.loads, run.stdout.splitlines())
        self.assertEqual(first, repeat)
        self.assertEqual(another["result"]["structuredContent"]["seed"], 2**31 - 1)
        full = first["result"]["structuredContent"]
        self.assertEqual(full, json.loads(first["result"]["content"][0]["text"]))
        self.assertIn("expected", full)
        self.assertIn("success", full)
        view = inspect["result"]["structuredContent"]
        self.assertEqual(set(view), {"seed", "day", "events", "before", "in_stock", "ledger"})
        self.assertEqual(view["day"], 30)
        self.assertEqual(view["before"]["spent"], full["before"]["spent"])
        self.assertEqual(sum(view["ledger"]), view["before"]["spent"])
        self.assertEqual(view["in_stock"], full["in_stock"])
        self.assertTrue(view["events"])
        self.assertEqual(
            set(view["events"][0]), {"id", "day", "effective", "source", "field", "value", "sku"}
        )


if __name__ == "__main__":
    unittest.main()
