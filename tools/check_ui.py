"""Smoke-test MemRoute in isolated headless Chrome. No external requests or saved browser state."""

import argparse
import re
from pathlib import Path

from playwright.sync_api import expect, sync_playwright

REPORT = Path(__file__).resolve().parents[1] / "results/report.html"
SECTIONS = ("overview", "policy", "benchmarks", "readers", "traces")


def layout(page, label):
    page.evaluate("() => new Promise(r=>requestAnimationFrame(()=>requestAnimationFrame(r)))")
    overflow = page.evaluate("""() => {
        const root = document.documentElement, w = root.clientWidth;
        if (root.scrollWidth <= w + 1) return null;
        return [w, root.scrollWidth, [...document.querySelectorAll('body *')].filter(el=>{
          const r=el.getBoundingClientRect();
          return r.width && (r.right>w+1 || r.left<-1);
        }).slice(0,6).map(el=>el.tagName+'#'+el.id+'.'+el.className)]
    }""")
    assert not overflow, (label, "horizontal overflow", overflow)
    for role in ("link", "button", "combobox", "textbox", "searchbox", "tab", "slider"):
        empty = page.get_by_role(role, name="", exact=True)
        if empty.count():
            raise AssertionError(
                (
                    label,
                    role,
                    "empty accessible name",
                    empty.first.evaluate("el=>el.outerHTML.slice(0,160)"),
                )
            )


def keyboard(page):
    page.keyboard.press("Tab")
    assert page.evaluate("""() => {
      const a=document.activeElement;
      return a !== document.body && a.matches(':focus-visible') &&
        a.getBoundingClientRect().width > 0 && a.getBoundingClientRect().height > 0;
    }"""), "Tab did not reach an interactive control"


def report(page, url):
    page.goto(url, wait_until="load")
    keyboard(page)
    picker = page.locator("#picker")
    expect(picker).to_have_value("router")
    original = page.locator("#standings tbody button[aria-pressed=true]").text_content()
    sort = page.locator("#standings thead th").nth(1)
    for direction in ("descending", "ascending"):
        sort.locator("button").click()
        expect(sort).to_have_attribute("aria-sort", direction)
        values = page.locator("#standings tbody tr").evaluate_all(
            "rows=>rows.map(r=>parseFloat(r.cells[1].innerText))"
        )
        assert len(values) == 12 and values == sorted(values, reverse=direction == "descending"), values
    picker.select_option("full")
    expect(page.locator("#map .lost")).to_have_count(0)
    expect(page.locator("#map .won")).to_have_count(180)
    page.locator("#standings tbody").get_by_role("button", name=original, exact=True).click()
    expect(picker).to_have_value("router")
    expect(page.locator("#map .lost")).to_have_count(8)
    tile = page.locator("#map .lost").last
    selected = tile.get_attribute("data-id")
    tile.click()
    expect(page.locator("#traces")).to_be_visible()
    expect(page.locator("#case")).to_contain_text(selected)
    expect(page.locator("#case .missing").first).to_be_visible()
    page.locator('nav a[href="#overview"]').click()
    page.locator("#misses").click()
    expect(page.locator("#traces")).to_be_visible()
    expect(page.locator("#count")).to_contain_text(re.compile(r"\b8\b"))
    expect(page.locator("#outcome")).to_have_value("loss")
    expect(page.locator("#second")).to_have_value("full")
    expect(page.locator("#first")).to_have_value("router")
    for section in SECTIONS:
        link = page.locator(f'a[href="#{section}"]:visible, [aria-controls="{section}"]:visible').first
        expect(link).to_be_visible()
        if section == "policy":
            link.focus()
            link.press("Enter")
        else:
            link.click()
        expect(page.locator("#" + section)).to_be_visible()
        for other in SECTIONS:
            if other != section:
                expect(page.locator("#" + other)).to_be_hidden()
        layout(page, section)
    for field, value in (
        ("first", "router"),
        ("second", "full"),
        ("scenario", "revoke"),
        ("outcome", "loss"),
    ):
        select = page.locator("#" + field)
        select.select_option(value)
        expect(select).to_have_value(value)
    count = page.locator("#count")
    expect(count).to_contain_text(re.compile(r"\b8\b"))
    item = page.locator("#case")
    first_item = item.text_content()
    page.locator("#next").click()
    expect(item).not_to_have_text(first_item)
    page.locator("#prev").click()
    expect(item).to_have_text(first_item)
    search = page.locator("#search")
    search.fill("test-f080ebfd6c2ca4b6")
    expect(item).to_contain_text("Rose Lake")
    expect(item).to_contain_text("e016")
    layout(page, "filtered trace")
    search.fill("nonexistent-12345")
    expect(page.locator("#next")).to_be_disabled()
    expect(item).not_to_contain_text("Rose Lake")
    page.locator("#reset").click()
    expect(search).to_have_value("")
    expect(page.locator("#next")).to_be_enabled()
    layout(page, "reset trace")


def compare(page, action):
    with page.expect_response("**/compare", timeout=15000) as response:
        action()
    res = response.value
    assert res.ok, (res.status, res.text()[:160])
    data = res.json()
    assert len(data["results"]) == 2
    for result in data["results"]:
        expect(page.locator("#cards")).to_contain_text(result["answer"], ignore_case=True)
    expect(page.locator("#run")).to_be_enabled()
    return data["results"][0]


def demo(page, url):
    result = compare(page, lambda: page.goto(url))
    assert result["evidence"] == ["e007"], result
    keyboard(page)
    layout(page, "demo")
    original_size = page.viewport_size
    for width in [1440, 375, original_size["width"]]:
        page.set_viewport_size(dict(width=width, height=900))
        layout(page, "resize")
        expect(page.locator("#wires > g")).to_have_count(2 if width > 960 else 0)
        ref = page.locator("#cards [data-ref=e007]").first
        ref.click()
        expect(ref).to_have_attribute("aria-pressed", "true")
        expect(page.locator("#event-e007.activeRow")).to_be_visible()
        ref.click()
        expect(ref).to_have_attribute("aria-pressed", "false")
        if width > 960:
            page.locator("#showAll").check()
            expect(page.locator("#wires > g")).to_have_count(6)
            page.locator("#showAll").uncheck()
            expect(page.locator("#wires > g")).to_have_count(2)
    edit = page.locator("#edit")
    history = page.locator("#history")
    context = page.locator("#context")
    apply = page.locator("#change [type=submit]")
    edit.click()
    layout(page, "editor")
    original = history.input_value()
    history.fill("test")
    context.fill("test")
    page.locator("#editor .actions [data-close]").click()
    expect(edit).to_be_focused()
    edit.click()
    expect(history).to_have_value(original)
    expect(context).to_have_value("")
    history.fill("X" * 241)
    apply.click()
    expect(page.locator("#invalid")).not_to_be_empty()
    history.fill(original + "\nDay 40 · User: For project Rose Park, the owner is Amira.")
    changed = compare(page, apply.click)
    assert changed["answer"] == "Amira" and changed["evidence"] == ["e008"], changed
    edit.click()
    context.fill("Day 60 · User: For project Rose Park, the owner is Iris.")
    updated = compare(page, apply.click)
    assert updated["answer"] == "Iris" and updated["evidence"] == ["now"], updated
    expect(page.locator("#event-now")).to_be_visible()
    reverted = compare(page, page.locator("#reset").click)
    assert reverted["evidence"] == ["e007"], reverted
    expect(page.locator("#event-now")).to_have_count(0)
    choices = page.locator('#cases button, #cases [role="tab"]')
    assert choices.count() >= 3, "Expected three example controls"
    for i in (1, 2, 0):
        result = compare(page, lambda: choices.nth(i).click())
        expected = ("e007", "e004", "e004")[i]
        assert result["evidence"] == [expected], result
        layout(page, f"demo {i + 1}")
    question = page.locator("#question")
    question.fill("As of day 10, who is the owner for project Rose Park?")
    result = compare(page, lambda: page.locator("#run").press("Enter"))
    assert result["answer"] == "Dana" and result["evidence"] == ["e001"], result
    layout(page, "custom history")
    result = compare(page, lambda: page.locator("#method").select_option("full"))
    assert result["answer"] == "Dana", result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--chrome", action="store_true", help="Use installed Chrome instead of Playwright Chromium"
    )
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--widths", nargs="+", type=int, default=[375, 768, 1440])
    parser.add_argument("--only", choices=["demo", "report", "both"], default="both")
    args = parser.parse_args()
    base = f"http://127.0.0.1:{args.port}/"
    errors = []
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True, channel="chrome" if args.chrome else None)
        for width in args.widths:
            for test, url in ((report, REPORT.as_uri()), (demo, base)):
                name = test.__name__
                if args.only not in (name, "both"):
                    continue
                page = browser.new_page(
                    viewport={"width": width, "height": 900}, service_workers="block"
                )
                page.set_default_timeout(4000)
                page.on("pageerror", lambda exc: errors.append((width, name, "uncaught", str(exc))))
                page.on(
                    "console",
                    lambda msg: (
                        errors.append((width, name, msg.type, msg.text))
                        if msg.type in ("error", "warning")
                        else None
                    ),
                )

                def local_only(route):
                    if (
                        route.request.url.startswith(base)
                        or route.request.url.split("#")[0] == REPORT.as_uri()
                    ):
                        route.continue_()
                    else:
                        errors.append((width, name, "unexpected request", route.request.url))
                        route.abort()

                page.route("**/*", local_only)
                start = len(errors)
                try:
                    test(page, url)
                except Exception as exc:
                    errors.append((width, name, type(exc).__name__, str(exc)[:700]))
                finally:
                    page.close()
                print(name, width, "ok" if start == len(errors) else "failed", flush=True)
        browser.close()
    if errors:
        for e in errors:
            print(*e)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
