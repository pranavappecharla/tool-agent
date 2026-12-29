"""Web tools, tested offline with saved HTML and a fake requests module."""

from agent import tools

DDG_PAGE = """
<div class="result results_links_deep result--ad">
  <a rel="nofollow" class="result__a" href="https://duckduckgo.com/y.js?ad_domain=x.com">Ad</a>
  <a class="result__snippet" href="#">Buy now</a>
</div>
<div class="result results_links_deep web-result">
  <h2 class="result__title">
    <a rel="nofollow" class="result__a" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fwww.umass.edu%2Fnews&amp;rut=abc">UMass <b>News</b> &amp; Media</a>
  </h2>
  <a class="result__snippet" href="#">The latest from <b>UMass Amherst</b>.</a>
</div>
<div class="result results_links_deep web-result">
  <a rel="nofollow" class="result__a" href="https://example.com/page">Example</a>
</div>
"""


class FakeResponse:
    def __init__(self, text="", content_type="text/html; charset=utf-8"):
        self.text, self.headers = text, {"Content-Type": content_type}
        self.status_code = 200

    def raise_for_status(self):
        pass


def test_parse_duckduckgo_unwraps_links_and_skips_ads():
    results = tools.parse_duckduckgo(DDG_PAGE)
    assert results == [
        {"title": "UMass News & Media", "url": "https://www.umass.edu/news",
         "snippet": "The latest from UMass Amherst."},
        {"title": "Example", "url": "https://example.com/page", "snippet": ""},
    ]
    assert all("y.js" not in r["url"] for r in results)


def test_web_search_uses_duckduckgo_without_key(monkeypatch):
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    monkeypatch.setattr(tools.requests, "post", lambda *a, **k: FakeResponse(DDG_PAGE))
    out = tools.web_search("umass news", max_results=1)
    assert out["results"][0]["url"] == "https://www.umass.edu/news"
    assert len(out["results"]) == 1


def test_web_search_reports_empty_results(monkeypatch):
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    monkeypatch.setattr(tools.requests, "post", lambda *a, **k: FakeResponse("<html>captcha</html>"))
    assert "error" in tools.web_search("anything")


def test_fetch_page_extracts_readable_text(monkeypatch):
    page = ("<html><head><title>Hello</title><style>p{}</style></head><body><nav>Menu</nav>"
            "<p>First   paragraph.</p><script>alert(1)</script><p>Second.</p></body></html>")
    monkeypatch.setattr(tools.requests, "get", lambda *a, **k: FakeResponse(page))
    out = tools.fetch_page("https://example.com")
    assert out["title"] == "Hello"
    assert out["text"] == "First paragraph. Second."
    assert out["truncated"] is False


def test_fetch_page_rejects_non_http():
    assert "error" in tools.fetch_page("file:///etc/passwd")


def test_fetch_page_rejects_non_html(monkeypatch):
    monkeypatch.setattr(tools.requests, "get", lambda *a, **k: FakeResponse("%PDF", "application/pdf"))
    assert "error" in tools.fetch_page("https://example.com/a.pdf")


def test_fetch_page_blocked_site_suggests_snippets(monkeypatch):
    blocked = FakeResponse("Forbidden")
    blocked.status_code = 403
    monkeypatch.setattr(tools.requests, "get", lambda *a, **k: blocked)
    out = tools.fetch_page("https://www.umass.edu/news")
    assert "snippets" in out["error"]


def test_bad_tavily_key_falls_back_to_duckduckgo(monkeypatch):
    monkeypatch.setenv("TAVILY_API_KEY", "wrong")

    def post(url, **k):
        if "tavily" in url:
            raise tools.requests.HTTPError("401 Client Error: Unauthorized")
        return FakeResponse(DDG_PAGE)

    monkeypatch.setattr(tools.requests, "post", post)
    out = tools.web_search("umass news")
    assert out["results"][0]["url"] == "https://www.umass.edu/news"
