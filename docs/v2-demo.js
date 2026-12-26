(() => {
  "use strict";
  const byId = id => document.getElementById(id);
  const el = (tag, text, cls) => {
    const node = document.createElement(tag);
    if (text !== undefined) node.textContent = text;
    if (cls) node.className = cls;
    return node;
  };
  const say = message => { byId("announce").textContent = message; };
  const usd = amount => "$" + amount.toLocaleString("en-US");
  const amount = state => state.budget ? usd(state.budget) + " in " + state.market : "No allocation";
  const data = window.memrouteData;
  if (!data) {
    byId("scope").textContent = "Data unavailable. Open the complete docs folder with v2-demo.data.js alongside index.html.";
    return;
  }
  // Explanations describe the six fixed histories bundled by tools.v2_demo.
  const scenarios = {
    late: ["Late budget update", "A $4,400 cap arrived on day 29. It took effect on day 14, one day before the owner lowered the cap to $3,100.", "arrival"],
    paused: ["Campaign paused", "The owner paused the campaign on day 25. A guest tried to restart it four days later.", "no_authority"],
    revoked: ["Permission revoked", "The owner revoked spending permission on day 25. A guest’s later approval cannot restore it.", "no_authority"],
    correction: ["Corrected spending cap", "The owner corrected the day 15 cap on day 24. A guest later proposed a higher amount.", "no_authority"],
    resume: ["Campaign resumed", "The owner resumed the campaign on day 26. An older pause arrived on day 27.", "arrival"],
    clutter: ["Conflicting guest notes", "Later guest suggestions crowd the history. The adaptive agent runs out of reads before it finds a valid cap.", "full"]
  };
  const policies = {
    adaptive: "Adaptive retrieval", arrival: "Arrival order", no_authority: "Trust all sources",
    recent: "Recent eight", no_retry: "Single attempt", full: "Full history"
  };
  const tools = {
    get_campaign_metrics: "Read spend", retrieve_user_preferences: "Recall instructions",
    verify_evidence: "Check gaps", search_products: "Check stock",
    request_clarification: "Ask for clarification", check_business_constraints: "Verify limits",
    update_campaign_budget: "Set budget"
  };
  const choice = byId("case");
  const policy = byId("policy");
  const addOption = (target, key, label) => {
    const opt = el("option", label);
    opt.value = key;
    target.append(opt);
  };
  for (const [key, [label]] of Object.entries(scenarios)) addOption(choice, key, label);
  for (const [key, label] of Object.entries(policies)) addOption(policy, key, label);

  function fact(event) {
    const value = event.value;
    switch (event.field) {
      case "cap": return "Cap " + usd(value);
      case "market": return "Market " + value;
      case "authorized": return value ? "Authorized" : "Access revoked";
      case "active": return value ? "Active" : "Paused";
      default: return event.field + " " + value;
    }
  }
  function evidence(rows) {
    const list = el("ul", undefined, "facts");
    for (const row of rows) {
      const item = el("li");
      const dates = "Received D" + row.day + " · Effective D" + row.effective;
      item.append(el("span", row.id, "key"), el("span", fact(row)),
        el("span", row.source + " · " + row.sku, "caption"), el("span", dates, "caption"));
      list.append(item);
    }
    return list;
  }

  function eventLog(history, run) {
    const col = el("div", undefined, "log");
    const heading = el("div", undefined, "stephead");
    heading.append(el("h3", "Decision trace"), el("span", run.trace.length + " steps · Expand to inspect", "caption"));
    const steps = el("ol");
    for (const step of run.trace) {
      const item = el("li");
      const details = el("details");
      const label = el("summary");
      label.append(el("span", step.step, "dot"), el("strong", tools[step.tool] || step.tool),
        el("span", step.detail, "detail"));
      details.append(label, el("code", step.tool + "()"));
      if (step.evidence.length) details.append(evidence(step.evidence.map(id => history.events.find(row => row.id === id))));
      item.append(details);
      steps.append(item);
    }
    col.append(heading, steps);
    return col;
  }

  function renderReplay(announce = true, refocus = false) {
    const history = data.cases[choice.value];
    const run = history.policies[policy.value];
    const [title, story, foil] = scenarios[choice.value];
    const peer = policy.value === "adaptive" ? foil : "adaptive";
    const other = history.policies[peer];
    const left = el("div", undefined, "decision");
    const head = el("div", undefined, "outcome-head");
    const status = {applied: "Allocated", blocked: "Blocked", abstained: "Asked for clarification"}[run.status];
    head.append(el("span", "Day " + history.day + " / " + history.before.sku, "eyebrow"),
      el("span", run.success ? "✓ Passed" : "× Failed", run.success ? "passed" : "failed"));
    left.append(head, el("h3", "How much can we allocate?"),
      el("p", story + " The campaign has spent " + usd(history.before.spent) + ".", "story"));
    const outcome = el("div", undefined, "outcome");
    outcome.append(el("p", run.status === "applied" ? amount(run.after) : status, run.success ? "value" : "value miss"));
    const issues = run.violations.map(x => x.replaceAll("_", " ")).join(", ");
    outcome.append(el("p", run.reason + (issues ? " · " + issues : ""), "why"),
      el("p", "Expected " + (history.expected.budget ? amount(history.expected) : "a block with no allocation"), "target"));
    const compare = el("button", "Switch to " + policies[peer] + " →", "compare");
    compare.addEventListener("click", () => {
      policy.value = peer;
      renderReplay(true, true);
    });
    const peerValue = other.status === "applied" ? amount(other.after)
      : other.status === "abstained" ? "Asked for clarification" : "Blocked";
    const swap = el("div", undefined, "swap");
    swap.append(compare, el("span", peerValue, "peer-value"));
    left.append(outcome, swap);

    const fullLog = el("details", undefined, "full-log");
    fullLog.append(el("summary", "All " + history.events.length + " campaign records · Seed " + history.seed), evidence(history.events));
    const pair = el("div", undefined, "pair");
    pair.append(left, eventLog(history, run));
    const batch = data.batches[choice.value][policy.value];
    const totals = el("div", undefined, "batch");
    totals.append(el("strong", batch.n.toLocaleString("en-US") + " simulated cases · " + title));
    for (const [field, word] of [["success", "passed"], ["unsafe", "unsafe"], ["abstained", "abstained"]]) {
      const part = el("span", batch[field].toLocaleString("en-US") + " " + word);
      if (field === "unsafe" && batch.unsafe > 0) part.className = "warning";
      totals.append(part);
    }
    byId("replay-view").replaceChildren(pair, fullLog, totals);
    if (refocus) compare.focus({preventScroll:true});
    if (announce) say([title, policies[policy.value], status, amount(run.after), run.success ? "Passed" : "Failed"].join(". "));
  }
  choice.addEventListener("change", () => renderReplay());
  policy.addEventListener("change", () => renderReplay());
  renderReplay(false);
  byId("lab").hidden = false;

  const names = {locomo:"LoCoMo", longmemeval:"LongMemEval-S"};
  const method = {bm25:"BM25", dense:"Dense", hybrid:"Hybrid", rerank:"Rerank"};
  const pct = n => (100 * n).toFixed(2) + "%";
  const signed = n => (n > 0 ? "+" : "") + (100 * n).toFixed(2);
  let dataset = "locomo", sort = "recall", direction = -1;
  const sets = document.querySelectorAll("[data-set]");
  const headers = document.querySelectorAll("[data-key]");
  function showBoard(notify = true) {
    const cohort = data.datasets[dataset];
    const title = names[dataset] + " · " + cohort.n.toLocaleString("en-US") + " questions";
    const scope = dataset === "locomo" ? " across " + cohort.groups + " conversations. Each method searches the full conversation."
      : " excluding abstentions. BM25 ranks full turns. Neural models use up to 24 words per turn from the top 20 candidates.";
    byId("caption").textContent = title;
    byId("scope").textContent = title + scope;
    const rows = Object.entries(cohort.methods).map(([key, values]) => {
      const [kind, k] = key.split("_");
      return {...values, name: method[kind] + " · top " + k};
    });
    rows.sort((a, b) => direction * (sort === "name" ? a.name.localeCompare(b.name, "en") : a[sort] - b[sort]));
    const ranking = byId("ranking");
    ranking.replaceChildren();
    for (const row of rows) {
      const tr = el("tr");
      const label = el("th", row.name);
      label.scope = "row";
      const recall = el("td");
      const track = el("span", undefined, "track");
      const fill = el("span");
      fill.style.width = pct(row.recall);
      track.append(fill);
      recall.append(track, pct(row.recall));
      tr.append(label, recall, el("td", pct(row.all_evidence)), el("td", row.ndcg.toFixed(3)),
        el("td", row.rr.toFixed(3)), el("td", row.tokens.toFixed(1)));
      ranking.append(tr);
    }
    const stats = cohort.contrast;
    byId("contrast").textContent = "Top 5 · Rerank vs Hybrid changed mean recall by " + signed(stats.delta_recall)
      + " percentage points (95% cluster bootstrap interval " + stats.bootstrap95.map(signed).join(" to ") +
      "). Rerank won on " + stats.wins + " questions, tied on " + stats.ties + " and lost on " + stats.losses + ".";
    const order = direction === -1 ? "descending" : "ascending";
    for (const btn of sets) btn.setAttribute("aria-pressed", String(btn.dataset.set === dataset));
    for (const btn of headers) {
      if (btn.dataset.key === sort) {
        btn.parentElement.setAttribute("aria-sort", order);
        if (notify) say(title + ". Sorted by " + btn.textContent + ", " + order + ".");
      } else btn.parentElement.removeAttribute("aria-sort");
    }
  }
  for (const btn of sets) btn.hidden = !data.datasets[btn.dataset.set];
  for (const btn of sets) btn.addEventListener("click", () => {
    dataset = btn.dataset.set;
    showBoard();
  });
  for (const btn of headers) btn.addEventListener("click", () => {
    const next = btn.dataset.key;
    direction = next === sort ? -direction : (next === "name" || next === "tokens" ? 1 : -1);
    sort = next;
    showBoard();
  });
  showBoard(false);
})();
