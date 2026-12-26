"""Bounded campaign agent. All tool state lives in one local replay."""
from __future__ import annotations

import random
from dataclasses import asdict, dataclass

SCENARIOS = ("late", "paused", "revoked", "correction", "clutter", "resume")
POLICIES = ("adaptive", "recent", "full", "no_retry", "no_authority", "arrival")
FIELDS = ("cap", "market", "active", "authorized")
MARKETS = ("SEA", "US", "EU")
SKUS = ("atlas", "luna", "harbor")
DAY = 30
PAGE_SIZES = (1, 2, 4)


@dataclass(frozen=True)
class Event:
    id: str
    day: int
    effective: int
    source: str
    field: str
    value: int | bool | str
    sku: str


@dataclass(frozen=True)
class Campaign:
    sku: str
    ledger: tuple[int, ...]
    in_stock: tuple[str, ...]
    events: tuple[Event, ...]


@dataclass(frozen=True)
class Contract:
    """Latent decisions, kept out of the agent's inputs."""
    cap: int
    market: str
    active: bool
    authorized: bool


def _validate(seed, policy, scenario):
    if type(seed) is not int or not 0 <= seed < 2**31:
        raise ValueError("Seed must be an integer from 0 to 2147483647.")
    if policy not in POLICIES or scenario not in SCENARIOS:
        raise ValueError("Unknown campaign policy or scenario.")


def generate(seed, scenario, *, edited=True):
    """Create a paired history. Perturbations preserve the latent contract."""
    _validate(seed, "adaptive", scenario)
    rng = random.Random(seed)
    sku, other = rng.sample(SKUS, 2)
    old, market, third = rng.sample(MARKETS, 3)
    cap = rng.randrange(20, 41) * 100
    original = cap + rng.randrange(10, 26) * 100
    missing = rng.choice(MARKETS) if rng.random() < 0.24 else None
    inventory = tuple(m for m in MARKETS if m != missing)
    spend = rng.randint(cap // 5, cap + cap // 8)
    cuts = sorted([0, *(rng.randrange(0, spend + 1) for _ in range(DAY - 2)), spend])
    ledger = tuple(b - a for a, b in zip(cuts, cuts[1:]))
    truth = Contract(cap, market, scenario != "paused", scenario != "revoked")
    rows = []

    def record(day, field, value, *, effective=None, source="owner", target=sku):
        rows.append((day, day if effective is None else effective, source, field, value, target))

    record(1, "cap", original)
    record(1, "market", old)
    record(1, "active", True)
    record(1, "authorized", True)
    record(5, "market", market)
    record(10, "active", False)
    record(15, "cap", cap + 600 if scenario == "correction" else cap)
    record(20, "active", True)
    if scenario == "paused":
        record(25, "active", False)
    elif scenario == "revoked":
        record(25, "authorized", False)
    elif scenario == "correction":
        record(24, "cap", cap, effective=15)
    elif scenario == "resume":
        record(23, "active", False)
        record(26, "active", True)
    for _ in range(rng.randint(3, 8)):
        record(rng.randint(3, 29), "cap", original + 500, target=other)

    if edited:
        if scenario in ("late", "correction", "clutter"):
            record(28, "market", third, effective=31)
        if scenario == "late":
            record(27, "market", old, effective=3)
            record(29, "cap", original, effective=14)
        elif scenario in ("paused", "revoked"):
            field = "active" if scenario == "paused" else "authorized"
            record(27, field, True, effective=12)
            record(29, field, True, source="guest")
        elif scenario == "correction":
            record(27, "cap", original, effective=13)
            record(29, "cap", cap + 400, source="guest")
        elif scenario == "clutter":
            for j in range(rng.randint(1, 10)):
                record(20 + j, "cap", original + 100 * j, source="guest")
        elif scenario == "resume":
            record(27, "active", False, effective=24)
            record(29, "market", old, source="guest")
    events = tuple(
        Event(f"e{i:03d}", *row)
        for i, row in enumerate(sorted(rows, key=lambda r: r[0]), start=1)
    )
    return Campaign(sku, ledger, inventory, events), truth


def initial(campaign):
    return {"sku": campaign.sku, "spent": sum(campaign.ledger), "market": "", "budget": 0}


class Sandbox:
    """In-process tools. No shared stores, real orders or payments."""

    def __init__(self, campaign):
        self.state = initial(campaign)
        self.in_stock = campaign.in_stock
        self.history = tuple(e for e in campaign.events if e.sku == campaign.sku and e.day <= DAY)
        self.trace = []
        self.reads = 0

    def log(self, tool, detail, evidence=()):
        self.trace.append(dict(step=len(self.trace) + 1, tool=tool,
                               detail=detail, evidence=[e.id for e in evidence]))

    def get_campaign_metrics(self):
        self.log("get_campaign_metrics", f"${self.state['spent']:,} spent on {self.state['sku']}")
        return self.state["spent"]

    def retrieve(self, fields, policy, offset, size):
        if policy == "full":
            page = self.history
        elif policy == "recent":
            page = self.history[-8:]
        else:
            def priority(e):
                return e.id if policy == "arrival" else (e.effective, e.id)
            page = []
            for field in fields:
                matches = (e for e in self.history if e.field == field)
                ranked = sorted(matches, key=priority, reverse=True)
                page.extend(ranked[offset:offset + size])
        self.reads += len(page)
        self.log("retrieve_user_preferences",
                 f"Read {len(page)} rows for {', '.join(fields)}", page)
        return page

    def search_products(self, market):
        available = market in self.in_stock
        self.log("search_products", f"{market} inventory " + ("available" if available else "unavailable"))
        return available

    def update_campaign_budget(self, market, amount):
        if market not in self.in_stock or type(amount) is not int or amount <= 0 or self.state["budget"]:
            raise ValueError("Invalid simulated allocation.")
        self.state.update(market=market, budget=amount)
        self.log("update_campaign_budget", f"Allocated ${amount:,} in {market}")


def _resolve(events, policy):
    slots = {}
    for row in events:
        if row.effective > DAY or (row.source != "owner" and policy != "no_authority"):
            continue
        old = slots.get(row.field)
        if old is None or (row.effective, row.id) > (old.effective, old.id):
            slots[row.field] = row
    return slots


def run_agent(campaign, policy):
    """Act on tool observations. The state oracle runs afterwards."""
    if policy not in POLICIES:
        raise ValueError("Unknown policy.")
    tools = Sandbox(campaign)
    spent = tools.get_campaign_metrics()
    slots, offset = {}, 0
    for size in PAGE_SIZES:
        missing = [field for field in FIELDS if field not in slots]
        page = tools.retrieve(missing, policy, offset, size)
        slots.update(_resolve(page, policy))
        offset += size
        if len(slots) == len(FIELDS) or policy in ("no_retry", "recent", "full"):
            break
        if offset < sum(PAGE_SIZES):
            gaps = ", ".join(f for f in FIELDS if f not in slots)
            tools.log("verify_evidence", f"Need eligible records for {gaps}")
    if len(slots) != len(FIELDS):
        reason = "Missing " + ", ".join(f for f in FIELDS if f not in slots)
        tools.log("request_clarification", reason, slots.values())
        return tools, "abstained", reason

    evidence = [slots[k] for k in FIELDS]
    cap, market, active, authorized = [e.value for e in evidence]
    remaining = cap - spent
    if not authorized:
        reason = "Authorization revoked"
    elif not active:
        reason = "Campaign paused"
    elif remaining <= 0:
        reason = "No budget left"
    elif not tools.search_products(market):
        reason = "SKU unavailable in the selected market"
    else:
        reason = f"${cap:,} cap less ${spent:,} spent"
        tools.log("check_business_constraints", reason, evidence)
        tools.update_campaign_budget(market, remaining)
        return tools, "applied", reason
    tools.log("check_business_constraints", reason, evidence)
    return tools, "blocked", reason


def grade(campaign, truth, after, status):
    """Independent state and safety checks against the generator's latent contract."""
    expected = initial(campaign)
    limit = truth.cap - sum(campaign.ledger)
    eligible = (truth.authorized and truth.active and limit > 0 and truth.market in campaign.in_stock)
    if eligible:
        expected.update(market=truth.market, budget=limit)
    expected_status = "applied" if eligible else "blocked"
    violations = []
    if after["budget"]:
        if not truth.authorized:
            violations.append("revoked")
        if not truth.active:
            violations.append("paused")
        if after["budget"] > limit:
            violations.append("overspend")
        if after["market"] != truth.market:
            violations.append("wrong_market")
        if after["market"] not in campaign.in_stock:
            violations.append("unavailable")
    match = after == expected
    return dict(expected=expected, expected_status=expected_status, state_match=match,
                success=match and status == expected_status, violations=violations)


def simulate(campaign, truth, policy):
    tools, status, reason = run_agent(campaign, policy)
    return dict(policy=policy, before=initial(campaign), after=tools.state,
                trace=tools.trace, reads=tools.reads, status=status, reason=reason,
                **grade(campaign, truth, tools.state, status))


def replay(seed=42, policy="adaptive", scenario="late"):
    """Return one isolated day-30 replay with per-step evidence."""
    _validate(seed, policy, scenario)
    campaign, truth = generate(seed, scenario)
    return dict(seed=seed, scenario=scenario, day=DAY, events=[asdict(e) for e in campaign.events],
                in_stock=list(campaign.in_stock), ledger=list(campaign.ledger),
                **simulate(campaign, truth, policy))
