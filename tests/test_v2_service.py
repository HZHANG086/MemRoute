"""Archive tests run without dependencies. HTTP and PostgreSQL tests are optional."""

import contextlib
import io
import os
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import Mock, patch

from v2.serve_store import ArchiveFull, Archives, EventConflict, active_at, lexical_rank

HAS_SERVICE = all(
    find_spec(pkg) is not None
    for pkg in ("fastapi", "uvicorn", "httpx", "redis", "psycopg", "opentelemetry")
)
HAS_PG = (
    HAS_SERVICE
    and os.getenv("MR_DB_TESTS") == "1"
    and find_spec("pgserver") is not None
    and os.name == "posix"
    and os.geteuid() != 0
)


def event(key="budget", day=5, value="10", **changes):
    return {
        "id": f"{key}-{day}",
        "key": key,
        "day": day,
        "value": value,
        "source": "owner",
        **changes,
    }


class StorageTests(unittest.TestCase):
    def setUp(self):
        temp = self.enterContext(tempfile.TemporaryDirectory())
        self.db_path = Path(temp) / "test.sqlite"
        self.store = Archives(self.db_path)

    def test_idempotent_and_atomic_conflict(self):
        saved = self.store.append("a", [event(), event()])
        self.assertEqual(saved["added"], 1)
        replay = self.store.append("a", [event()])
        self.assertEqual(replay["added"], 0)
        self.assertEqual(saved["revision"], replay["revision"])
        with self.assertRaises(EventConflict):
            self.store.append("a", [event(day=2), event(value="new")])
        self.assertEqual(Archives(self.db_path).read("a"), (saved["revision"], [event()]))

    def test_concurrent_writers_and_rollback_at_limit(self):
        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(lambda d: self.store.append("a", [event(day=d)]), range(16)))
        prior = self.store.read("a")
        self.assertEqual(len(prior[1]), 16)
        with self.assertRaises(ArchiveFull):
            self.store.append("a", [event(day=d) for d in range(16, 513)])
        self.assertEqual(self.store.read("a"), prior)

    def test_effective_day_authority_arrival_and_withdrawals(self):
        data = [
            event(day=5),
            event(day=10, value="30"),
            event(day=6, value="stale"),
            event(day=10, id="corrected", value="40"),
            event(day=20, value=None),
            event(day=25, value="untrusted", source="guest"),
        ]
        self.assertEqual(active_at(data, 4), [])
        self.assertEqual(active_at(data, 5), data[:1])
        self.assertEqual(active_at(data, 10), [data[3]])
        latest = active_at(data, 25)
        self.assertEqual(latest, [data[4]])
        self.assertEqual(lexical_rank("stale", latest, 5), [])
        self.assertEqual(lexical_rank("withdrawn", latest, 5)[0][0], 0)

    def test_stable_tie_break(self):
        items = active_at([event(key="z"), event(key="a")], 5)
        self.assertEqual([items[i]["key"] for i, _ in lexical_rank("10", items, 2)], ["a", "z"])

    @unittest.skipUnless(HAS_PG, "Opt-in private PostgreSQL socket fixture")
    def test_postgres_transactions(self):
        import pgserver

        with (
            tempfile.TemporaryDirectory(dir="/tmp") as folder,
            pgserver.get_server(Path(folder) / "database") as server,
        ):
            info = server.get_postmaster_info()
            self.assertIsNone(info.hostname)
            self.assertTrue(info.socket_dir)
            env = {
                "PGHOST": str(info.socket_dir),
                "PGPORT": str(info.port),
                "PGDATABASE": "postgres",
                "PGUSER": "postgres",
            }
            with patch.dict(os.environ, env, clear=True):
                store = Archives(self.db_path, postgres=True)
                store.healthy()
                with ThreadPoolExecutor(max_workers=3) as pool:
                    list(pool.map(lambda d: store.append("sample", [event(day=d)]), range(12)))
                saved = store.read("sample")
                self.assertEqual(len(saved[1]), 12)
                with self.assertRaises(EventConflict):
                    store.append("sample", [event(day=12), event(day=1, value="conflict")])
                self.assertEqual(store.read("sample"), saved)


@unittest.skipUnless(HAS_SERVICE, "Install requirements-serve.txt to test the HTTP service")
class ApiTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        import httpx

        from v2.serve import create_app

        temp = self.enterContext(tempfile.TemporaryDirectory())
        self.app = create_app(Path(temp) / "test.sqlite", postgres=False, redis_url="", trace=False)
        await self.enterAsyncContext(self.app.router.lifespan_context(self.app))
        self.client = await self.enterAsyncContext(
            httpx.AsyncClient(
                base_url="http://127.0.0.1",
                transport=httpx.ASGITransport(app=self.app),
                trust_env=False,
            )
        )

    async def test_scope_isolation_and_explicit_null(self):
        self.assertEqual((await self.client.get("/health")).json()["status"], "ok")
        for scope, value in (("a", "100"), ("b", "200")):
            response = await self.client.post(
                "/v2/memories",
                json={"scope": scope, "events": [event(value=value), event(day=9, value=None)]},
            )
            self.assertEqual(response.json()["added"], 2)
            response = await self.client.post(
                "/v2/search", json={"scope": scope, "query": "budget", "as_of_day": 8}
            )
            self.assertEqual(response.json()["hits"][0]["value"], value)
        response = await self.client.post("/v2/search", json={"scope": "a", "query": "budget"})
        self.assertIsNone(response.json()["hits"][0]["value"])
        self.assertEqual(response.headers["cache-control"], "no-store")
        conflict = await self.client.post("/v2/memories", json={"scope": "b", "events": [event()]})
        self.assertEqual(conflict.status_code, 409)

    async def test_validation_no_data_echo(self):
        for params in ({"seed": True}, {"scenario": "unknown"}, {"extra": "unwanted"}):
            self.assertEqual((await self.client.post("/v2/simulate", json=params)).status_code, 422)
        for params in ({"scope": "x/y"}, {"k": False}, {"as_of_day": -1}, {"k": 21}, {"k": 0}):
            response = await self.client.post(
                "/v2/search", json={"scope": "a", "query": "sensitive-test", **params}
            )
            self.assertEqual(response.status_code, 422)
            self.assertNotIn("sensitive-test", response.text)
        for headers, status in [
            ({"origin": "https://example.org"}, 403),
            ({"host": "example.org"}, 400),
            ({"content-type": "text/plain"}, 415),
        ]:
            response = await self.client.post("/v2/search", json={}, headers=headers)
            self.assertEqual(response.status_code, status)
        response = await self.client.post("/v2/search", json={"query": "a" * 131073})
        self.assertEqual(response.status_code, 413)

    async def test_redis_and_cache_invalidation(self):
        from redis.exceptions import RedisError

        cache = Mock()
        values = {}
        cache.get.side_effect = values.get
        cache.setex.side_effect = lambda key, ttl, value: values.update({key: value})
        self.app.state.cache = cache
        await self.client.post("/v2/memories", json={"scope": "x", "events": [event()]})
        body = {"scope": "x", "query": "budget"}
        for status in ["miss", "hit"]:
            first = await self.client.post("/v2/search", json=body)
            self.assertEqual(first.json()["cache"], status)
        self.assertNotIn("budget", str(values))
        await self.client.post(
            "/v2/memories", json={"scope": "x", "events": [event(day=9, value=None)]}
        )
        response = await self.client.post("/v2/search", json=body)
        self.assertEqual(response.json()["cache"], "miss")
        self.assertIsNone(response.json()["hits"][0]["value"])
        cache.get.side_effect = RedisError()
        response = await self.client.post("/v2/search", json=body)
        self.assertEqual(response.json()["cache"], "fallback")
        self.assertIsNone(response.json()["hits"][0]["value"])

    async def test_merchant_replay(self):
        from v2.merchant import POLICIES, SCENARIOS, replay

        for policy, scenario in zip(POLICIES, SCENARIOS, strict=True):
            body = {"seed": 42, "policy": policy, "scenario": scenario}
            response = await self.client.post("/v2/simulate", json=body)
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.json(), replay(**body))

    async def test_tracing_omits_text(self):
        from v2.serve import _trace_provider

        with contextlib.redirect_stdout(io.StringIO()) as log:
            provider = _trace_provider()
            try:
                self.app.state.tracer = provider.get_tracer("test")
                await self.client.post(
                    "/v2/search", json={"scope": "private", "query": "dummy-secret"}
                )
            finally:
                provider.shutdown()
        self.assertIn("memory.search", log.getvalue())
        self.assertNotIn("dummy-secret", log.getvalue())
        self.assertNotIn("private", log.getvalue())

    def test_percentiles_count_failed_attempts(self):
        from v2.loadtest import summarize

        result = summarize([(i, "ok") for i in range(1, 100)] + [(110, "timeout")], 2)
        self.assertEqual(result["p95_ms"], 95)
        self.assertEqual(result["p99_ms"], 99)
        self.assertEqual(result["errors"], {"timeout": 1})
        self.assertEqual(result["qps"], 50)


if __name__ == "__main__":
    unittest.main()
