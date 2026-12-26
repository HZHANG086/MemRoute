"""Exercise the disposable local Compose stack via HTTP. No application credentials."""
import json
import uuid
from urllib.request import ProxyHandler, Request, build_opener


def check(call):
    health = call("/health")
    if health != {"status": "ok", "store": "postgres", "redis_configured": True}:
        raise RuntimeError("Expected the PostgreSQL/Redis stack on loopback")
    scope = "smoke-" + uuid.uuid4().hex
    query = {"scope": scope, "query": "campaign", "k": 2}

    def write(name, value, day):
        result = call("/v2/memories", {"scope": scope, "events": [
            {"id": name, "key": "campaign", "value": value, "day": day}
        ]})
        if result["added"] != 1:
            raise RuntimeError("Write was not acknowledged")

    def read(expected, cache, **kwargs):
        result = call("/v2/search", {**query, **kwargs})
        if [h["value"] for h in result["hits"]] != [expected] or result["cache"] != cache:
            raise RuntimeError(f"Unexpected evidence or cache state, expected {cache}")

    write("first", "active", 2)
    read("active", "miss")
    read("active", "hit")
    write("next", None, 7)
    read(None, "miss")
    read("active", "miss", as_of_day=4)
    result = call("/v2/simulate", {"seed": 43, "scenario": "late", "policy": "adaptive"})
    if not result["success"] or result["after"]["budget"] != 440:
        raise RuntimeError("Campaign replay did not match the reference")
    print("Verified PostgreSQL writes, Redis hits and invalidation, as-of search and campaign replay.")


def http(path, body=None):
    url = "http://127.0.0.1:8877" + path
    data = json.dumps(body).encode() if body is not None else None
    request = Request(url, data=data, headers={"Content-Type": "application/json"})
    with build_opener(ProxyHandler({})).open(request, timeout=10) as response:
        return json.load(response)


if __name__ == "__main__":
    check(http)
