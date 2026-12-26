"""Line-delimited MCP over stdio for the deterministic, offline merchant simulator."""

import json
import sys

from . import __version__
from .merchant import POLICIES, SCENARIOS, replay

VERSIONS = ("2025-11-25", "2025-06-18")
MAX_LINE = 16_384  # Bytes including the newline. No batch envelopes.
SEED_MAX = 2**31 - 1
EVENT_KEYS = ("id", "day", "effective", "source", "field", "value", "sku")


def _schema(description, *, with_policy):
    properties = {
        "seed": {"type": "integer", "minimum": 0, "maximum": SEED_MAX, "default": 42},
        "scenario": {"type": "string", "enum": list(SCENARIOS), "default": "late"},
    }
    if with_policy:
        properties["policy"] = {"type": "string", "enum": list(POLICIES), "default": "adaptive"}
    return {
        "description": description,
        "inputSchema": {"type": "object", "properties": properties, "additionalProperties": False},
        "annotations": {"readOnlyHint": True, "idempotentHint": True, "openWorldHint": False},
    }


TOOLS = {
    "inspect_campaign": _schema(
        "Read a synthetic merchant's events and state before the day 30 decision.",
        with_policy=False,
    ),
    "replay_campaign": _schema(
        "Run an isolated simulation and return its trace, resulting state and evaluation label.",
        with_policy=True,
    ),
}


def _call(name, arguments):
    allowed = TOOLS[name]["inputSchema"]["properties"]
    seed = arguments.get("seed", 42)
    if (
        arguments.keys() - allowed.keys()
        or type(seed) is not int
        or not 0 <= seed <= SEED_MAX
        or arguments.get("scenario", "late") not in allowed["scenario"]["enum"]
        or arguments.get("policy", "adaptive") not in POLICIES
    ):
        message = {"type": "text", "text": "Invalid campaign arguments."}
        return {"content": [message], "isError": True}
    data = replay(**arguments)
    if name == "inspect_campaign":
        # Project individual fields so adding a diagnostic later cannot expose labels.
        data = {
            "seed": data["seed"],
            "day": data["day"],
            "ledger": data["ledger"],
            "in_stock": data["in_stock"],
            "before": {key: data["before"][key] for key in ("spent", "budget", "market", "sku")},
            "events": [{key: event[key] for key in EVENT_KEYS} for event in data["events"]],
        }
    text = json.dumps(data, allow_nan=False, separators=(",", ":"))
    return {
        "content": [{"type": "text", "text": text}],
        "structuredContent": data,
        "isError": False,
    }


def _error(request_id, code, message):
    return {"jsonrpc": "2.0", "id": request_id, "error": {"code": code, "message": message}}


class Session:
    """Only handshake state persists between requests on one connection."""

    def __init__(self):
        self.initialized = False
        self.ready = False

    def handle(self, request):
        if (
            not isinstance(request, dict)
            or request.get("jsonrpc") != "2.0"
            or "result" in request
            or "error" in request
        ):
            return _error(None, -32600, "Invalid request")
        method = request.get("method")
        if not isinstance(method, str) or not method:
            return _error(None, -32600, "Invalid method")
        params = request.get("params", {})
        if "id" not in request:
            if (
                method == "notifications/initialized"
                and self.initialized
                and isinstance(params, dict)
            ):
                self.ready = True
            return None
        ident = request["id"]
        if type(ident) not in (int, str):
            return _error(None, -32600, "Invalid request ID")
        if not isinstance(params, dict):
            return _error(ident, -32602, "Expected named parameters")
        if method == "initialize":
            if self.initialized:
                return _error(ident, -32600, "Session already initialized")
            version = params.get("protocolVersion")
            client = params.get("clientInfo")
            if not (
                isinstance(version, str)
                and version
                and isinstance(params.get("capabilities"), dict)
                and isinstance(client, dict)
                and all(isinstance(client.get(key), str) for key in ("name", "version"))
            ):
                return _error(ident, -32602, "Invalid initialization parameters")
            self.initialized = True
            result = {
                "protocolVersion": version if version in VERSIONS else VERSIONS[0],
                "serverInfo": {"name": "memroute-merchant", "version": __version__},
                "capabilities": {"tools": {"listChanged": False}},
            }
        elif method == "ping":
            result = {}
        elif not self.ready:
            return _error(ident, -32002, "Complete the initialization handshake first")
        elif method == "tools/list":
            if set(params) - {"_meta"}:
                return _error(ident, -32602, "This server returns all tools in one page")
            result = {"tools": [dict(name=k, **v) for k, v in TOOLS.items()]}
        elif method == "tools/call":
            name, arguments = params.get("name"), params.get("arguments", {})
            if not isinstance(name, str) or name not in TOOLS:
                return _error(ident, -32602, "Unknown tool")
            if set(params) - {"name", "arguments", "_meta"} or not isinstance(arguments, dict):
                return _error(ident, -32602, "Invalid tool parameters")
            try:
                result = _call(name, arguments)
            except Exception:
                return _error(ident, -32603, "Simulation failed")
        else:
            return _error(ident, -32601, "Method not found")
        return {"jsonrpc": "2.0", "id": ident, "result": result}


def _unique_keys(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("Duplicate field")
    return obj


def _nonfinite(_):
    raise ValueError("Invalid number")


def serve(source, sink):
    """Process one request per UTF-8 line. Only protocol frames go to stdout."""
    session = Session()
    while line := source.readline(MAX_LINE + 1):
        if len(line) > MAX_LINE:
            # Discard the remainder without treating any suffix as another request.
            while line and not line.endswith(b"\n"):
                line = source.readline(MAX_LINE + 1)
            response = _error(None, -32600, "Request too large")
        else:
            try:
                request = json.loads(
                    line.decode("utf-8"), object_pairs_hook=_unique_keys, parse_constant=_nonfinite
                )
            except (ValueError, RecursionError):
                response = _error(None, -32700, "Parse error")
            else:
                response = session.handle(request)
        if response is not None:
            frame = json.dumps(response, allow_nan=False, separators=(",", ":"))
            sink.write(frame.encode() + b"\n")
            sink.flush()


if __name__ == "__main__":
    serve(sys.stdin.buffer, sys.stdout.buffer)
