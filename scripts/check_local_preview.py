"""Headless acceptance of the full local preview; external requests are blocked."""
from __future__ import annotations

import argparse
import json
import re
import threading
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from playwright.sync_api import expect, sync_playwright

ROOT = Path(__file__).resolve().parents[1]


class QuietHandler(SimpleHTTPRequestHandler):
    def log_message(self, *args):
        pass


def assert_markdown_download(download, post_id, markdown):
    assert download.suggested_filename == f"spaces-{post_id}.md"
    heading, separator, body = markdown.partition("\n\n---\n")
    assert separator
    credit = "> Markdown 下载来源：[科学空间索引（GitHub）](https://github.com/caojiaolong/spaces-index)"
    expected = heading + "\n>\n" + credit + separator + body
    assert Path(download.path()).read_bytes() == expected.encode("utf8")


def check_feedback_size(button, status):
    size = """n => [n.getBoundingClientRect().width, n.getBoundingClientRect().height,
        n.closest('.post-card, .article-heading').offsetHeight]"""
    before = button.evaluate(size)
    button.click()
    expect(button).to_have_class(re.compile(r"\bis-copied\b"))
    assert "Markdown 已复制" in status.aria_snapshot()
    expect(status).to_have_css("clip-path", "inset(50%)")
    assert button.evaluate(size) == before
    expect(button).not_to_have_class(re.compile(r"\bis-copied\b"))
    assert button.evaluate(size) == before


def check_completed_revisit(page, origin, catalog):
    posts = [p for p in catalog["posts"] if p["id"] in {"12014", "9902"}]
    page.route("**/catalog.json", lambda route: route.fulfill(json=catalog | {"posts": posts}))
    page.goto(origin)
    page.evaluate("""() => {
        localStorage.setItem('spaces-index-reading-progress-v1', JSON.stringify({12014: 100, 9902: 23}));
        localStorage.setItem('spaces-index-last-read-post-v1', '9902');
    }""")
    page.reload()
    expect(page.locator("#continue-reading a").first).to_have_attribute("href", re.compile(r"/article/9902/\?"))
    muon = page.locator('.post-card[data-reading-post="12014"] h3 a')
    title = next(p["title"] for p in posts if p["id"] == "12014")
    pending = []
    pattern = "**/mirror/12014/article.json"
    page.route(pattern, lambda route: pending.append(route))
    with page.expect_request(pattern):
        muon.click()
    page.go_back()
    banner = page.locator("#continue-reading")
    expect(banner.locator("a").first).to_have_text(title)
    pending[0].abort()
    page.unroute(pattern)
    page.reload()
    restart = banner.get_by_role("link", name="从头再读：" + title)
    expect(restart).to_contain_text("100%")
    assert restart.get_attribute("href") == banner.locator("a").first.get_attribute("href")
    restart.click()
    expect(page.locator("#reader-credits #reader-status")).to_be_attached()
    expect(page.locator("#reader-title")).to_have_text(title)
    assert page.evaluate("scrollY") == 0
    page.close()


def check_summary_math(page, origin, catalog, results_dir):
    post = next(p for p in catalog["posts"] if p["id"] == "11885")
    series = next(s for s in catalog["series"] if s["id"] == post["seriesId"])
    page.route("**/catalog.json", lambda route: route.fulfill(json=catalog | {
        "posts": [post], "series": [series], "readCountsEndpoint": "",
    }))
    for route in ("", "#/explore", "#/topics/" + post["topics"][0], "#/series/" + series["id"]):
        page.goto(origin + "/" + route)
        summary = page.locator(".post-summary").first
        expect(summary.locator("mjx-container")).to_have_count(2)
        assert summary.inner_text().endswith("步骤与结果。")
        assert summary.evaluate("n => n.scrollHeight <= n.clientHeight + 1")
        expect(page.get_by_role("button", name="展开小结", exact=False)).to_have_count(0)
    page.set_viewport_size({"width": 390, "height": 844})
    page.goto(origin + "/#/explore?q=单调性假设")
    card = page.locator(".post-card").first
    expect(card.locator(".post-summary mjx-container")).to_have_count(2)
    expect(card.locator(".is-topic-link").first).to_have_css("font-weight", "400")
    assert not page.evaluate("document.documentElement.scrollWidth > innerWidth")
    card.screenshot(path=results_dir / "summary-math-mobile.png")

    # Complete display math and a cut-off expression can occur in the same excerpt.
    truncated = r"\begin{array}{c}\begin{aligned}x&=1\end{aligned}\\…"
    mixed = r"行内 \(x_1\)，独立公式 \[y^2=z\]。摘录末尾 " + truncated
    page.route("**/catalog.json", lambda route: route.fulfill(json=catalog | {
        "posts": [post | {"sourceSummary": mixed}], "readCountsEndpoint": "",
    }))
    page.reload()
    summary = page.locator(".post-summary").first
    expect(summary.locator("mjx-container")).to_have_count(2)
    expect(summary.locator('mjx-container[display="true"]')).to_have_count(1)
    assert summary.inner_text().endswith(truncated)
    page.close()


def check_search_and_resume(context, origin):
    page = context.new_page()
    page.emulate_media(reduced_motion="reduce")
    page.goto(origin + "/#/explore?q=rwkv7&year=2000")
    reset = page.get_by_role("link", name="清除筛选，保留搜索词")
    reset.click()
    card = page.locator('.post-card[data-reading-post="11945"]')
    excerpt = card.locator(".body-excerpt")
    expect(excerpt.locator("mark")).to_have_text("RWKV7")
    excerpt.click()
    hit = page.locator(".search-passage")
    expect(hit).to_contain_text("RWKV7")
    assert abs(hit.bounding_box()["y"] - page.locator("#site-header").bounding_box()["height"] - 20) < 5
    expect(page.locator("#reader-credits #reader-status")).to_be_attached()
    expect(page.locator("#reader-credits #reader-status")).to_be_hidden()
    page.goto(origin + "/#/explore?q=rwkv7")
    card.locator("h3 a").click()
    page.locator("#reader-credits #reader-status").wait_for(state="attached")
    assert page.evaluate("scrollY") == 0
    for width in (320, 390):
        page.set_viewport_size({"width": width, "height": 844})
        tools = page.locator(".reading-tools")
        toc = page.locator("#toc-panel summary")
        header = page.locator(".article-heading").bounding_box()
        sidebar = page.locator(".reader-sidebar").bounding_box()
        assert header["y"] + header["height"] <= sidebar["y"]
        assert sidebar["y"] + sidebar["height"] <= page.locator("#article").bounding_box()["y"]
        before = tools.bounding_box()
        toc.click()
        expect(page.locator("#reader-toc")).to_be_visible()
        after = tools.bounding_box()
        assert abs(after["y"] - before["y"]) < 1 and abs(after["x"] - before["x"]) < 1
        assert page.locator("#reader-toc").bounding_box()["y"] >= after["y"] + after["height"]
        assert toc.bounding_box()["x"] + toc.bounding_box()["width"] <= after["x"]
        page.locator(".reader-sidebar").screenshot(path=ROOT / f".cache/preview-check/mobile-toc-{width}.png")
        toc.click()
    page.set_viewport_size({"width": 1440, "height": 1000})
    smaller, larger = page.locator("#font-smaller"), page.locator("#font-larger")
    while smaller.is_enabled():
        smaller.click()
    expect(smaller).to_be_disabled()
    expect(page.locator("#article")).to_have_css("font-size", "14px")
    page.reload()
    expect(smaller).to_be_disabled()
    page.set_viewport_size({"width": 390, "height": 844})
    expect(page.locator("#article")).to_have_css("font-size", "13px")
    page.set_viewport_size({"width": 1440, "height": 1000})
    while larger.is_enabled():
        larger.click()
    expect(larger).to_be_disabled()
    blocks = page.locator("#article p[data-body-block]")
    block = blocks.nth(blocks.count() // 2)
    block_id = block.get_attribute("data-body-block")
    block.evaluate("n => scrollBy(0, n.getBoundingClientRect().top - document.querySelector('#site-header').offsetHeight - 18)")
    page.wait_for_function("id => JSON.parse(localStorage.getItem('spaces-reader-place-11945'))?.block === id", arg=block_id)
    page.close()
    page = context.new_page()
    page.goto(origin)
    page.locator("#continue-reading .continue-count").click()
    page.locator("#reader-credits #reader-status").wait_for(state="attached")
    page.wait_for_function("""id => Math.abs(document.querySelector('#article [data-body-block="' + id + '"]').getBoundingClientRect().top
        - document.querySelector('#site-header').offsetHeight - 18) < 5""", arg=block_id)
    page.close()


def check_view_counts(page, origin, catalog):
    # Use three real chapters with controlled counts so every sort fits on one page.
    by_id = {post["id"]: post for post in catalog["posts"]}
    series = next(s for s in catalog["series"] if len(s["postIds"]) >= 3
                  and all(i in catalog["mirrors"] for i in s["postIds"][:3]))
    popular, first_visit, missing = series["postIds"][:3]
    posts = [by_id[i] for i in (popular, first_visit, missing)]
    endpoint = origin + "/views"
    page.route("**/catalog.json", lambda route: route.fulfill(json=catalog | {
        "posts": posts, "readCountsEndpoint": endpoint, "series": [series],
    }))
    bulk_requests = []
    page.route(endpoint, lambda route: bulk_requests.append(route))
    page.goto(origin)
    def label(post_id):
        return page.locator(f'.post-card [data-view-count="{post_id}"]')

    expect(label(popular)).to_be_attached()
    expect(label(popular)).to_be_hidden()

    # A visit can complete while an earlier bulk snapshot is still in flight.
    page.route(f"{endpoint}/{first_visit}", lambda route: route.fulfill(json={"views": 1}))
    page.locator(f'.post-card[data-reading-post="{first_visit}"] h3 a').click()
    expect(page.locator("#reader-views")).to_have_text("阅读量 1")
    expect(page.locator(".article-byline > #reader-views:last-child .icon-views")).to_be_visible()
    expect(page.locator("#reader-series .icon-series")).to_be_visible()
    page.go_back()
    expect(label(first_visit)).to_have_text("阅读量 1")
    assert len(bulk_requests) == 1 and bulk_requests[0].request.method == "GET"
    bulk_requests[0].fulfill(json={"counts": {popular: 1234, first_visit: 0}})
    expect(label(popular)).to_have_text("阅读量 1,234")
    expect(label(first_visit)).to_have_text("阅读量 1")
    expect(label(missing)).to_be_hidden()

    for sort in ("relevance", "latest", "oldest", "title", "views"):
        page.evaluate("sort => navigate('/explore', new URLSearchParams({sort}))", sort)
        expect(label(popular)).to_have_text("阅读量 1,234")
        expect(label(first_visit)).to_have_text("阅读量 1")
        expect(label(missing)).to_be_hidden()
    card = page.locator(f'.post-card[data-reading-post="{popular}"]')
    expect(card.locator(".post-details > :last-child > .view-count:last-child .icon-views")).to_be_visible()
    expect(card.locator(".post-series-link .icon-series")).to_be_visible()
    for width in (1440, 390):
        page.set_viewport_size({"width": width, "height": 900})
        card.screenshot(path=str(ROOT / f".cache/preview-check/series-views-{width}.png"))
    page.set_viewport_size({"width": 1440, "height": 1000})
    card.locator(".post-series-link").click()
    expect(page.locator(f'.timeline [data-view-count="{popular}"]')).to_have_text("阅读量 1,234")
    page.evaluate("name => navigate(topicPath(name))", by_id[popular]["topics"][0])
    expect(label(popular)).to_have_text("阅读量 1,234")

    page.unroute(endpoint)
    page.route(endpoint, lambda route: route.fulfill(json={"counts": {popular: 0}}))
    with page.expect_response(endpoint):
        page.reload()
    expect(label(popular)).to_be_attached()
    expect(label(popular)).to_be_hidden()
    page.route(f"{endpoint}/{popular}", lambda route: route.fulfill(json={"views": 0}))
    with page.expect_response(f"{endpoint}/{popular}"):
        page.locator(f'.post-card[data-reading-post="{popular}"] h3 a').click()
    expect(page.locator("#reader-actions")).to_be_visible()
    expect(page.locator("#reader-views")).to_be_hidden()
    page.unroute(endpoint)
    page.route(endpoint, lambda route: route.fulfill(status=503))
    page.goto(f"{origin}/index.html#/explore?sort=views")
    expect(page.locator(".search-notice")).to_contain_text("阅读量暂不可用")
    expect(label(popular)).to_be_hidden()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--channel", default="msedge")
    args = parser.parse_args()
    site = ROOT / "build/preview"
    results_dir = ROOT / ".cache/preview-check"
    results_dir.mkdir(parents=True, exist_ok=True)
    catalog = json.loads((site / "catalog.json").read_text(encoding="utf8"))
    assert catalog["localPreview"]
    readable = set(catalog["mirrors"])
    unavailable = set(catalog["unavailableMirrors"])
    assert readable.isdisjoint(unavailable)
    assert readable | unavailable == {p["id"] for p in catalog["posts"]}
    server = ThreadingHTTPServer(("127.0.0.1", 0), partial(QuietHandler, directory=str(site)))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    origin = f"http://127.0.0.1:{server.server_port}"
    results = {"catalog_articles": len(catalog["posts"]), "readable_articles": len(catalog["mirrors"]), "samples": {}}
    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(channel=args.channel, headless=True)
            context = browser.new_context(permissions=["clipboard-read", "clipboard-write"], viewport={"width": 1440, "height": 1000})
            context.route("**/*", lambda route: route.continue_() if route.request.url.startswith(origin + "/") else route.abort())
            page = context.new_page()
            page.emulate_media(reduced_motion="reduce")
            errors = []
            page.on("pageerror", lambda error: errors.append(str(error)))
            page.goto(origin)
            first_article = page.locator('.post-card:has(h3 a[href^="/article/"])').first
            first_article.wait_for()
            first_id = first_article.get_attribute("data-reading-post")
            with page.expect_download() as listed:
                first_article.get_by_role("button", name="下载 Markdown").click()
            assert_markdown_download(listed.value, first_id, (ROOT / f"data/articles/{first_id}/article.md").read_text(encoding="utf8"))
            page.screenshot(path=str(results_dir / "home-desktop.png"))
            page.set_viewport_size({"width": 390, "height": 844})
            page.screenshot(path=str(results_dir / "home-mobile.png"))
            assert not page.evaluate("document.documentElement.scrollWidth > innerWidth"), page.evaluate("[...document.querySelectorAll('body *')].filter(n => n.getBoundingClientRect().right > innerWidth + 1).slice(0, 8).map(n => [n.tagName, n.className, n.getBoundingClientRect().right])")
            page.set_viewport_size({"width": 1440, "height": 1000})
            public_site = "https://caojiaolong.github.io/spaces-index/"
            share_url = public_site + "article/" + first_article.get_attribute("data-reading-post") + "/"
            first_article.get_by_role("button", name="分享文章链接").click()
            expect(first_article.get_by_role("status")).to_have_text("文章链接已复制")
            expect(first_article.get_by_role("status")).to_have_css("clip-path", "inset(50%)")
            expect(first_article.locator(".is-copied")).to_have_attribute("aria-label", "分享文章链接")
            assert page.evaluate("navigator.clipboard.readText()") == share_url
            for width in (390, 1440):
                page.set_viewport_size({"width": width, "height": 844})
                check_feedback_size(first_article.get_by_role("button", name="复制 Markdown"), first_article.get_by_role("status"))
            first_article.locator("h3 a").click()
            page.locator("#reader-actions:not([hidden])").wait_for()
            assert "/article/" in page.url
            page.get_by_role("button", name="分享文章链接").click()
            expect(page.locator("#reader-copy-status")).to_have_text("文章链接已复制")
            expect(page.locator("#reader-copy-status")).to_have_css("clip-path", "inset(50%)")
            expect(page.locator("#share-article.is-copied")).to_be_visible()
            assert page.evaluate("navigator.clipboard.readText()") == share_url
            for width in (390, 1440):
                page.set_viewport_size({"width": width, "height": 1000})
                check_feedback_size(page.locator("#copy-markdown"), page.locator("#reader-copy-status"))
            page.evaluate("Object.defineProperty(navigator, 'clipboard', { configurable: true, value: undefined })")
            page.locator("#share-article").click()
            fallback = page.get_by_role("textbox", name="文章分享链接")
            expect(page.locator("#reader-copy-status")).to_have_css("clip-path", "none")
            expect(fallback).to_be_visible()
            expect(fallback).to_have_value(share_url)
            assert fallback.evaluate("n => n.selectionStart === 0 && n.selectionEnd === n.value.length")
            page.evaluate("delete navigator.clipboard")
            family = page.get_by_role("combobox", name="正文字体")
            def pick_font(label):
                family.click()
                page.get_by_role("option", name=label, exact=True).click()
                expect(family).to_have_text(label)
                expect(family).to_be_focused()

            expect(family).to_have_text("默认")
            for option, preferred in (("宋体", "Songti SC"), ("楷体", "Kaiti SC"), ("黑体", "Microsoft YaHei")):
                pick_font(option)
                assert preferred in page.locator("#article p").first.evaluate("n => getComputedStyle(n).fontFamily")
            page.reload()
            expect(family).to_have_text("黑体")
            for width in (320, 390):
                page.set_viewport_size({"width": width, "height": 740})
                family.click()
                menu = page.get_by_role("listbox", name="正文字体")
                expect(menu.get_by_role("option", name="黑体")).to_be_focused()
                box = menu.bounding_box()
                nav = page.locator(".main-nav").bounding_box()
                assert box["x"] >= 0 and box["x"] + box["width"] <= width
                assert box["y"] + box["height"] <= nav["y"]
                page.screenshot(path=results_dir / f"font-menu-{width}.png")
                page.keyboard.press("End")
                page.keyboard.press("Escape")
                expect(family).to_be_focused()
                expect(family).to_have_text("黑体")
            family.press("ArrowDown")
            page.keyboard.press("End")
            page.keyboard.press("Enter")
            expect(family).to_have_text("楷体")
            pick_font("黑体")
            page.set_viewport_size({"width": 1440, "height": 1000})
            for post_id in ("12024", "9902", "11885", "9119", "11767", "10922", "3511", "9938", "6877", "391", "25", "49", "1564", "1268", "2224"):
                page.goto(f"{origin}/index.html#/article/{post_id}")
                page.locator("#reader-status").wait_for(state="attached")
                page.wait_for_function("document.querySelector('#reader-status').textContent.includes('已排版') || document.querySelector('#reader-status').textContent.includes('无法排版') || document.querySelector('#reader-status').textContent.includes('排版失败')", timeout=60000)
                assert page.locator("#reader-actions").is_visible(), post_id
                if post_id in {"1268", "2224"}:
                    assert "兼容格式" in page.locator("#reader-status").inner_text()
                assert not page.locator("#article script, #article iframe, #article embed, #article object").count()
                expected = (ROOT / "data/articles" / post_id / "article.md").read_text(encoding="utf8")
                page.get_by_role("button", name="Markdown 源码", exact=True).click()
                assert page.locator("#markdown-source").input_value() == expected
                page.locator("#copy-markdown").click()
                page.wait_for_function("document.querySelector('#reader-copy-status').textContent.includes('已复制')")
                assert page.evaluate("navigator.clipboard.readText()").replace("\r\n", "\n") == expected
                with page.expect_download() as download:
                    page.locator("#download-markdown").click()
                assert_markdown_download(download.value, post_id, expected)
                page.get_by_role("button", name="阅读", exact=True).click()
                counts = {"formulas": page.locator("mjx-container").count(), "formula_errors": page.locator('mjx-merror, [data-mml-node="merror"]').count(),
                          "tables": page.locator("#article table").count(), "code_blocks": page.locator("#article pre").count(),
                          "inert_embeds": page.locator(".source-attachment").count()}
                assert counts["formula_errors"] == 0, (post_id, counts)
                if post_id == "3511": assert counts["tables"] > 0
                if post_id == "9938":
                    assert counts["code_blocks"] == 7
                    expect(family).to_have_text("黑体")
                    assert "mono" in page.locator("#article pre code").first.evaluate("n => getComputedStyle(n).fontFamily")
                if post_id == "25": assert counts["inert_embeds"] == 2
                if post_id == "49": assert page.locator(".source-warnings").is_visible()
                if post_id == "11885":
                    # Balance the wide reading column against the visible contents rail.
                    assert page.locator("#article").evaluate("""article => {
                        const box = article.getBoundingClientRect();
                        const rail = document.querySelector('.reader-sidebar').getBoundingClientRect();
                        const offset = (box.left + box.right - document.documentElement.clientWidth) / 2;
                        return box.width >= 900 && offset >= 40 && offset <= 90 && rail.right < box.left;
                    }""")
                    # View switching must not leave the last, hidden heading active.
                    page.evaluate("scrollTo(0, 0)")
                    page.wait_for_function("document.querySelector('#reader-toc a').getAttribute('aria-current') === 'location'")
                    toc = page.locator("#reader-toc a")
                    assert toc.count() == page.locator("#article h2, #article h3").count()
                    toc.nth(2).click()
                    page.wait_for_function("document.querySelectorAll('#reader-toc a')[2].getAttribute('aria-current') === 'location'")
                    assert int(page.locator("#reading-percent").inner_text().rstrip("%")) > 0
                    page.locator("#font-larger").click()
                    assert page.locator("#article").evaluate("n => getComputedStyle(n).fontSize") == "19px"
                    pick_font("宋体")
                    assert page.locator("#article").evaluate("n => getComputedStyle(n).fontSize") == "19px"
                    pick_font("黑体")
                    page.locator("#font-smaller").click()
                    toc.last.click()
                    page.wait_for_function("document.querySelector('#reader-toc a:last-child').getAttribute('aria-current') === 'location'")
                    assert page.locator("#series-pagination a").count() > 0
                    assert page.locator('#article a[href^="/article/"]').count() > 0
                    page.evaluate("scrollTo(0, 0)")
                    while page.locator("html").get_attribute("data-theme") != "dark":
                        page.locator("#theme-toggle").click()
                    assert page.locator("html").get_attribute("data-theme") == "dark"
                    page.screenshot(path=str(results_dir / "reader-dark.png"))
                    page.locator("#theme-toggle").click()
                    results["reading_tools"] = {"toc": True, "progress": True, "font_size": True, "font_family": True, "share_link": True, "theme": True, "series_navigation": True}
                page.evaluate("scrollTo(0, 0)")
                if post_id in {"9902", "11885", "3511", "9938", "25"}:
                    page.screenshot(path=str(results_dir / f"{post_id}-desktop.png"))
                page.set_viewport_size({"width": 390, "height": 844})
                page.wait_for_function("!document.querySelector('#toc-panel').open")
                if post_id == "11885":
                    size_row = page.locator(".reading-size").bounding_box()
                    assert family.bounding_box()["y"] >= size_row["y"] + size_row["height"]
                    assert page.locator("#article").evaluate("""article => {
                        const box = article.getBoundingClientRect();
                        return Math.abs(box.left + box.right - document.documentElement.clientWidth) < 2;
                    }""")
                assert not page.evaluate("document.documentElement.scrollWidth > innerWidth"), post_id
                if post_id in {"12024", "9902", "11885", "3511"}:
                    page.screenshot(path=str(results_dir / f"{post_id}-mobile.png"))
                page.set_viewport_size({"width": 1440, "height": 1000})
                results["samples"][post_id] = counts | {"copy_exact": True, "download_exact": True, "mobile_overflow": False}
            # Preserve the original exploration, topic and series page structure.
            for route, name in (("explore?q=Muon", "explore"), ("topics", "topics"), ("series", "series")):
                page.goto(f"{origin}/index.html#/{route}")
                page.locator("#main h1").wait_for()
                page.screenshot(path=str(results_dir / f"{name}-desktop.png"))
            page.goto(f"{origin}/reader.html?id=11885")
            page.locator("#reader-actions:not([hidden])").wait_for()
            page.locator("#series-pagination a").first.click()
            page.wait_for_url(lambda url: "/article/11882/?" in url)
            # Unknown article IDs remain unavailable even though numeric paths
            # are supported; the catalogue is the publication/preview boundary.
            page.goto(f"{origin}/reader.html?id=999999999")
            page.get_by_role("heading", name="Markdown 暂不可用").wait_for()
            assert page.locator("#reader-actions").is_hidden()
            assert page.locator("#reader-original").is_hidden()
            counts_page = context.new_page()
            counts_page.on("pageerror", lambda error: errors.append(str(error)))
            check_view_counts(counts_page, origin, catalog)
            summaries_page = context.new_page()
            summaries_page.on("pageerror", lambda error: errors.append(str(error)))
            check_summary_math(summaries_page, origin, catalog, results_dir)
            check_search_and_resume(context, origin)
            check_completed_revisit(context.new_page(), origin, catalog)
            assert errors == [], errors
            results["browser_errors"] = errors
            browser.close()
    finally:
        server.shutdown()
        server.server_close()
    (results_dir / "results.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf8")
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
