"""Single-file interactive experiment report. No CDN or browser dependencies."""

import json

from .ui import ASSETS, frame


def render(summary, rows, public=None, models=None) -> str:
    """Embed only fields consumed by the dashboard. Visible evidence is shared by ID."""
    cases = {}
    for row in rows:
        case = cases.setdefault(
            row["id"],
            {
                "id": row["id"],
                "scenario": row["scenario"],
                "question": row["question"],
                "gold": row["gold"],
                "texts": {},
                "trials": {},
            },
        )
        trial = {
            k: row.get(k) for k in ("prediction", "success", "action", "error", "tokens", "latency_ms")
        }
        trial["ids"] = []
        for record in row["visible"]:
            rid = record["id"]
            # Distinct local slots may reuse an identifier across providers.
            slot = rid
            while slot in case["texts"] and case["texts"][slot] != record["text"]:
                slot += "*"
            case["texts"][slot] = record["text"]
            trial["ids"].append([rid, slot])
        case["trials"][row["strategy"]] = trial
    payload = {
        "summary": {
            k: summary.get(k)
            for k in (
                "config",
                "overall",
                "scenarios",
                "router",
                "paired",
                "stress",
                "nli",
                "adapters",
                "timing",
                "public_route",
                "matched",
            )
        },
        "cases": list(cases.values()),
        "public": (public or {}).get("datasets", {}),
        "models": [
            {
                "name": m.get("name") or m.get("model", "Model"),
                "methods": m.get("methods", {}),
                "first_line": m.get("first_line"),
                "diagnostics": m.get("diagnostics"),
                "judge": {
                    k: v
                    for k, v in (m.get("judge") or {}).items()
                    if k not in ("rows", "completions", "by_order")
                },
            }
            for m in (models or [])
        ],
    }
    # Raw script text must not contain a closing tag or an HTML comment opener.
    encoded = json.dumps(payload, ensure_ascii=True, separators=(",", ":"), allow_nan=False)
    page = frame((ASSETS / "report.html").read_text(encoding="utf8"))
    return page.replace("__MEMROUTE_DATA__", encoded.replace("<", r"\u003c"))
