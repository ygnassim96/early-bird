import datetime as dt
import json
import re
from urllib.parse import parse_qs, urlsplit

import pytest
import requests

from collector import collect, config, feedhealth as fh, fetching
from collector.util import iso, load_jsonl

NOW = dt.datetime(2026, 12, 7, 12, 0, tzinfo=dt.timezone.utc)
FEED = {"id": "f1", "outlet": "Example", "feed": "Main", "category": "2 Global general",
        "url": "https://example.com/rss", "tier": 2, "notes": ""}


def rss(*items):
    body = "".join(
        f"<item><title>{t}</title><link>{l}</link><pubDate>{d}</pubDate>{extra}</item>" for t, l, d, extra in items)
    return f'<?xml version="1.0"?><rss version="2.0"><channel><title>t</title>{body}</channel></rss>'.encode()


def gn(domain, title, link, date, source_href=None, source="Pub"):
    href = f' url="{source_href}"' if source_href else ""
    return (f"{title} - {source}", link, date, f"<source{href}>{source}</source>")


class Resp:
    def __init__(self, status=200, content=b"", headers=None):
        self.status_code, self.content, self.headers = status, content, headers or {}


class Scripted:
    """requests.get stand-in that plays back a list of responses or exceptions."""
    def __init__(self, *steps):
        self.steps, self.calls = list(steps), []

    def __call__(self, url, headers=None, timeout=None):
        self.calls.append(dict(headers or {}))
        step = self.steps.pop(0) if len(self.steps) > 1 else self.steps[0]
        if isinstance(step, Exception):
            raise step
        return step


NOSLEEP = dict(sleep=lambda s: None)


class FastLimiter(fetching.HostLimiter):
    def __init__(self):
        super().__init__(gaps={}, default=0)


# ------------------------------------------------------------------ fetching

def test_403_is_not_retried_and_is_named_blocked():
    get = Scripted(Resp(403))
    r = fetching.fetch_feed(FEED, limiter=FastLimiter(), get=get, **NOSLEEP)
    assert (r["kind"], r["status"], r["attempts"]) == ("blocked", 403, 1)
    assert len(get.calls) == 1


def test_404_is_gone_and_not_retried():
    r = fetching.fetch_feed(FEED, limiter=FastLimiter(), get=Scripted(Resp(404)), **NOSLEEP)
    assert (r["kind"], r["attempts"]) == ("gone", 1)


def test_429_honours_retry_after_then_succeeds():
    sleeps = []
    get = Scripted(Resp(429, headers={"Retry-After": "7"}), Resp(200, b"<rss/>"))
    r = fetching.fetch_feed(FEED, limiter=FastLimiter(), get=get, sleep=sleeps.append)
    assert r["kind"] == "ok" and r["attempts"] == 2
    assert 7 <= sleeps[0] < 8


def test_429_that_never_clears_gives_up_as_rate_limited():
    get = Scripted(Resp(429))
    r = fetching.fetch_feed(FEED, limiter=FastLimiter(), get=get, **NOSLEEP)
    assert (r["kind"], r["attempts"]) == ("rate_limited", fetching.MAX_ATTEMPTS)


def test_5xx_retries_with_growing_backoff():
    sleeps = []
    r = fetching.fetch_feed(FEED, limiter=FastLimiter(), get=Scripted(Resp(503)), sleep=sleeps.append)
    assert r["kind"] == "server_error" and r["attempts"] == fetching.MAX_ATTEMPTS
    assert sleeps[1] > sleeps[0]


def test_406_retries_once_with_plain_accept_header():
    get = Scripted(Resp(406), Resp(200, b"<rss/>"))
    r = fetching.fetch_feed(FEED, limiter=FastLimiter(), get=get, **NOSLEEP)
    assert r["kind"] == "ok"
    assert get.calls[0]["Accept"] != "*/*" and get.calls[1]["Accept"] == "*/*"


def test_timeout_and_network_errors_are_reported_not_raised():
    r = fetching.fetch_feed(FEED, limiter=FastLimiter(), get=Scripted(requests.Timeout()), **NOSLEEP)
    assert r["kind"] == "timeout" and r["attempts"] == fetching.MAX_ATTEMPTS
    r = fetching.fetch_feed(FEED, limiter=FastLimiter(), get=Scripted(requests.ConnectionError()), **NOSLEEP)
    assert r["kind"] == "network"


def test_unexpected_exception_never_escapes():
    r = fetching.fetch_feed(FEED, limiter=FastLimiter(), get=Scripted(RuntimeError("boom")), **NOSLEEP)
    assert r["kind"] == "internal" and "boom" in r["error"]


def test_host_limiter_spaces_requests_and_cools_down():
    clock = {"t": 100.0}
    slept = []
    def sleep(s):
        slept.append(s); clock["t"] += s
    lim = fetching.HostLimiter(gaps={"a.com": 2.0}, default=0, clock=lambda: clock["t"], sleep=sleep)
    lim.wait("a.com"); lim.wait("a.com"); lim.wait("a.com")
    assert slept == [pytest.approx(2.0), pytest.approx(2.0)]
    lim.wait("other.com")
    assert len(slept) == 2                      # other hosts are not slowed
    lim.cooldown("a.com", 10)
    lim.wait("a.com")
    assert slept[-1] >= 9


def test_google_news_has_a_slower_lane():
    assert fetching.HOST_GAP["news.google.com"] > fetching.DEFAULT_GAP


# ------------------------------------------------------------------ parsing

def test_expected_domain_from_site_search():
    f = dict(FEED, url="https://news.google.com/rss/search?q=site%3Atheguardian.com%2Fworld+when%3A1d&hl=en-US&gl=US&ceid=US:en")
    assert collect.expected_domain(f) == "theguardian.com"
    f = dict(FEED, url="https://news.google.com/rss/search?q=site:www.reuters.com+when:1d")
    assert collect.expected_domain(f) == "reuters.com"
    assert collect.expected_domain(FEED) is None
    assert collect.expected_domain(dict(FEED, url="https://news.google.com/rss/headlines/section/topic/WORLD")) is None


def test_publisher_restricted_search_drops_other_publishers():
    f = dict(FEED, outlet="CNN", url="https://news.google.com/rss/search?q=site%3Acnn.com+when%3A1d")
    xml = rss(
        gn("cnn.com", "Real CNN story", "https://news.google.com/rss/articles/A1", "Mon, 07 Dec 2026 10:00:00 GMT",
           "https://www.cnn.com", "CNN"),
        gn("cnn.com", "Syndicated copy", "https://news.google.com/rss/articles/A2", "Mon, 07 Dec 2026 10:00:00 GMT",
           "https://news.yahoo.com", "Yahoo News"),
        gn("cnn.com", "No source url", "https://news.google.com/rss/articles/A3", "Mon, 07 Dec 2026 10:00:00 GMT",
           None, "CNN"))
    info = collect.parse_feed_full(xml, f, NOW)
    assert [a["title"] for a in info["articles"]] == ["Real CNN story", "No source url"]
    assert info["off_publisher"] == 1 and info["unverified_publisher"] == 1
    assert {a["outlet"] for a in info["articles"]} == {"CNN"}      # attributed to publisher, not Google News


def test_newest_date_comes_from_all_entries_even_old_ones():
    xml = rss(("Old", "https://example.com/o", "Mon, 30 Nov 2026 10:00:00 GMT", ""))
    info = collect.parse_feed_full(xml, FEED, NOW)
    assert info["articles"] == [] and info["error"] is None          # valid feed, nothing recent
    assert info["newest"] == dt.datetime(2026, 11, 30, 10, tzinfo=dt.timezone.utc)


def test_html_page_is_not_a_feed():
    info = collect.parse_feed_full(b"<html><body>Please enable JS</body></html>", FEED, NOW)
    assert info["error"] in ("unparseable", "no items") and info["articles"] == []


def test_future_dates_are_clamped():
    xml = rss(("Future", "https://example.com/f", "Mon, 07 Dec 2027 10:00:00 GMT", ""))
    assert collect.parse_feed_full(xml, FEED, NOW)["articles"][0]["published"] == iso(NOW)


# ------------------------------------------------------------------ run(): isolation, dedup, health fields

def _setup(tmp_path, monkeypatch, rows):
    monkeypatch.setattr(config, "DATA", tmp_path)
    csv = tmp_path / "feeds.csv"
    csv.write_text("category,outlet,feed,url,poll_tier,volume,confidence,notes\n" + "\n".join(rows) + "\n")
    monkeypatch.setattr(config, "FEEDS_CSV", csv)


def test_one_broken_feed_does_not_stop_the_run(tmp_path, monkeypatch):
    _setup(tmp_path, monkeypatch, [
        "2 Global general,Good,Main,https://good.example/rss,2,med,likely,",
        "2 Global general,Bad,Main,https://bad.example/rss,2,med,likely,",
        "2 Global general,Boom,Main,https://boom.example/rss,2,med,likely,"])
    xml = rss(("Fine story", "https://good.example/a", "Mon, 07 Dec 2026 10:00:00 GMT", ""))
    def fetcher(feed):
        if "boom" in feed["url"]:
            raise RuntimeError("fetcher exploded")
        if "bad" in feed["url"]:
            feed["_fetch"] = {"status": 403, "kind": "blocked", "attempts": 1, "content_type": None, "elapsed": 0.1}
            return feed, None, "HTTP 403"
        return feed, xml, None
    assert collect.run(now=NOW, fetcher=fetcher) == 1
    state = json.loads((tmp_path / "feed_state.json").read_text())
    by = {f["outlet"]: state[f["id"]] for f in collect.load_feeds()}
    assert by["Good"]["consecutive_failures"] == 0 and by["Good"]["newest_item"] == "2026-12-07T10:00:00Z"
    assert by["Bad"]["last_error"] == "HTTP 403" and by["Bad"]["last_kind"] == "blocked" and by["Bad"]["last_status"] == 403
    assert by["Bad"]["last_failure"] == iso(NOW)
    assert by["Boom"]["last_error"].startswith("internal")
    assert (tmp_path / "feed_health.json").exists() and (tmp_path / "feed_health.md").exists()


def test_failed_feed_is_never_disabled_and_recovers(tmp_path, monkeypatch):
    _setup(tmp_path, monkeypatch, ["2 Global general,Flaky,Main,https://flaky.example/rss,2,med,likely,"])
    xml = rss(("Back again", "https://flaky.example/a", "Sun, 20 Dec 2026 09:00:00 GMT", ""))
    t = NOW
    for _ in range(6):                                   # fail repeatedly
        collect.run(force=True, now=t, fetcher=lambda f: (f, None, "HTTP 403"))
        t += dt.timedelta(days=2)
    feed = collect.load_feeds()[0]
    st = json.loads((tmp_path / "feed_state.json").read_text())[feed["id"]]
    assert st["consecutive_failures"] == 6
    assert collect.is_due(feed, st, t + dt.timedelta(days=1))        # still retried, at most daily
    assert collect.run(now=t + dt.timedelta(days=1), fetcher=lambda f: (f, xml, None)) == 1
    st = json.loads((tmp_path / "feed_state.json").read_text())[feed["id"]]
    assert st["consecutive_failures"] == 0 and st["last_error"] is None


def test_duplicates_across_feeds_are_collapsed_and_direct_link_wins(tmp_path, monkeypatch):
    _setup(tmp_path, monkeypatch, [
        "1 Wires,BBC (via Google News),site,https://news.google.com/rss/search?q=site%3Abbc.com,1,high,likely,",
        "2 Global general,BBC,World,https://feeds.example/bbc,1,high,likely,"])
    gxml = rss(gn("bbc.com", "Storm hits coast", "https://news.google.com/rss/articles/Z1",
                  "Mon, 07 Dec 2026 09:00:00 GMT", "https://www.bbc.com", "BBC"))
    dxml = rss(("Storm hits coast", "https://www.bbc.com/news/1", "Mon, 07 Dec 2026 09:00:00 GMT", ""))
    fetcher = lambda f: (f, gxml if "google" in f["url"] else dxml, None)
    assert collect.run(now=NOW, fetcher=fetcher) == 1
    kept = load_jsonl(tmp_path / "articles.jsonl")
    assert len(kept) == 1 and kept[0]["url"] == "https://www.bbc.com/news/1"      # direct link kept
    # reverse order, direct first: the Google News duplicate is skipped
    (tmp_path / "articles.jsonl").unlink(); (tmp_path / "feed_state.json").unlink()
    _setup(tmp_path, monkeypatch, [
        "2 Global general,BBC,World,https://feeds.example/bbc,1,high,likely,",
        "1 Wires,BBC (via Google News),site,https://news.google.com/rss/search?q=site%3Abbc.com,1,high,likely,"])
    assert collect.run(now=NOW, fetcher=fetcher) == 1
    assert len(load_jsonl(tmp_path / "articles.jsonl")) == 1


def test_different_outlets_with_same_headline_are_both_kept(tmp_path, monkeypatch):
    _setup(tmp_path, monkeypatch, [
        "2 Global general,A,Main,https://a.example/rss,1,high,likely,",
        "2 Global general,B,Main,https://b.example/rss,1,high,likely,"])
    mk = lambda host: rss(("Same headline", f"https://{host}/x", "Mon, 07 Dec 2026 09:00:00 GMT", ""))
    assert collect.run(now=NOW, fetcher=lambda f: (f, mk(f["url"].split("/")[2]), None)) == 2


# ------------------------------------------------------------------ classification

def _st(**kw):
    base = {"last_checked": iso(NOW), "consecutive_failures": 0, "last_ok": iso(NOW), "items_in_feed": 10,
            "newest_item": iso(NOW - dt.timedelta(hours=2)), "undated": 0, "off_publisher": 0}
    base.update(kw)
    return base


def test_classify_working_stale_partial_blocked_broken():
    f = dict(FEED, tier=1)
    assert fh.classify(f, _st(), NOW)[0] == fh.WORKING
    assert fh.classify(f, _st(newest_item=iso(NOW - dt.timedelta(hours=40))), NOW)[0] == fh.STALE
    assert fh.classify(dict(f, tier=4), _st(newest_item=iso(NOW - dt.timedelta(hours=40))), NOW)[0] == fh.WORKING
    assert fh.classify(f, _st(items_in_feed=10, off_publisher=6), NOW)[0] == fh.PARTIAL
    assert fh.classify(f, _st(items_in_feed=5, undated=5, newest_item=None), NOW)[0] == fh.PARTIAL
    assert fh.classify(f, _st(consecutive_failures=1, last_error="timeout", last_kind="timeout"), NOW)[0] == fh.PARTIAL
    failed = dict(consecutive_failures=9, last_error="HTTP 403", last_ok=None)
    assert fh.classify(f, _st(**failed), NOW)[0] == fh.BLOCKED
    assert fh.classify(f, _st(consecutive_failures=9, last_error="HTTP 404", last_ok=None), NOW)[0] == fh.BROKEN
    assert fh.classify(f, _st(consecutive_failures=9, last_error="no items", last_ok=None), NOW)[0] == fh.BROKEN
    assert fh.classify(f, {}, NOW)[0] == fh.NOT_CHECKED


def test_http_200_alone_is_not_working():
    # fetched fine (kind ok) but the feed holds only week-old articles
    st = _st(newest_item=iso(NOW - dt.timedelta(days=7)), last_kind="ok", last_status=200)
    assert fh.classify(dict(FEED, tier=1), st, NOW)[0] == fh.STALE


def test_rate_limited_recently_ok_is_partial_otherwise_blocked():
    f = dict(FEED, tier=1)
    st = _st(consecutive_failures=5, last_error="HTTP 429", last_kind="rate_limited")
    assert fh.classify(f, st, NOW)[0] == fh.PARTIAL
    st = _st(consecutive_failures=5, last_error="HTTP 429", last_kind="rate_limited", last_ok=iso(NOW - dt.timedelta(days=30)))
    assert fh.classify(f, st, NOW)[0] == fh.BLOCKED


def test_outlet_rollup_uses_best_feed_and_flags_dead_publishers():
    feeds = [dict(FEED, id="1", outlet="Alpha", feed="x"), dict(FEED, id="2", outlet="Alpha (via Google News)", feed="y"),
             dict(FEED, id="3", outlet="Beta", feed="x"), dict(FEED, id="4", outlet="Gamma", feed="x"),
             dict(FEED, id="5", outlet="Delta", feed="x")]
    state = {"1": _st(consecutive_failures=9, last_error="HTTP 403", last_ok=None),
             "2": _st(items_recent=4),
             "3": _st(consecutive_failures=9, last_error="HTTP 404", last_ok=None),
             "4": _st(consecutive_failures=9, last_error="HTTP 403", last_ok=None)}
    rep = fh.build_report(feeds, state, NOW)
    by = {o["outlet"]: o["status"] for o in rep["outlets"]}
    assert by == {"Alpha": fh.WORKING, "Beta": fh.NO_RSS, "Gamma": fh.BLOCKED, "Delta": fh.NOT_CHECKED}
    s = rep["summary"]
    assert s["feeds_configured"] == 5 and s["outlets_configured"] == 4
    assert s["feeds_blocked"] == 2 and s["feeds_broken"] == 1 and s["feeds_working"] == 1
    assert s["feeds_returning_recent_articles"] == 1
    assert {f["outlet"] for f in rep["failures"]} == {"Alpha", "Beta", "Gamma"}
    md = fh.render_markdown(rep)
    assert "Feeds configured | 5" in md and "Beta" in md


# ------------------------------------------------------------------ live probe

def test_probe_flags_html_served_with_status_200():
    get = Scripted(Resp(200, b"<!DOCTYPE html><html>Access denied</html>", {"content-type": "text/html"}))
    st = fh.probe(FEED, NOW, limiter=FastLimiter(), get=get, **NOSLEEP)
    assert st["last_error"].startswith("HTTP 200 but") and st["last_kind"] == "not_a_feed"
    assert fh.classify(FEED, st, NOW)[0] == fh.BROKEN


def test_probe_good_feed_records_checks():
    xml = rss(("Fresh", "https://example.com/a", "Mon, 07 Dec 2026 10:00:00 GMT", ""))
    get = Scripted(Resp(200, xml, {"content-type": "application/rss+xml"}))
    st = fh.probe(dict(FEED, tier=1), NOW, limiter=FastLimiter(), get=get, **NOSLEEP)
    assert (st["last_status"], st["format"], st["items_in_feed"], st["items_recent"]) == (200, "rss20", 1, 1)
    assert st["newest_item"] == "2026-12-07T10:00:00Z"
    assert fh.classify(dict(FEED, tier=1), st, NOW)[0] == fh.WORKING


def test_live_check_reports_cross_feed_duplicates():
    a = dict(FEED, id="a", outlet="BBC", feed="World", url="https://a.example/rss")
    b = dict(FEED, id="b", outlet="BBC", feed="Top", url="https://b.example/rss")
    c = dict(FEED, id="c", outlet="Other", feed="All", url="https://c.example/rss")
    same = rss(("Shared story", "https://x.example/1", "Mon, 07 Dec 2026 10:00:00 GMT", ""))
    other = rss(("Unrelated", "https://c.example/9", "Mon, 07 Dec 2026 10:00:00 GMT", ""))
    get = lambda url, headers=None, timeout=None: Resp(200, other if "c.example" in url else same)
    out = fh.live_check([a, b, c], NOW, limiter=FastLimiter(), get=get, **NOSLEEP)
    assert out["a"]["duplicate_pct"] == 100 and out["a"]["duplicate_of"] == "BBC / Top"
    assert out["c"]["duplicate_pct"] == 0
    assert "_articles" not in out["a"]


def test_live_check_keeps_failure_history():
    get = lambda url, headers=None, timeout=None: Resp(403)
    prior = {"f1": {"consecutive_failures": 20, "last_ok": "2026-11-01T00:00:00Z"}}
    out = fh.live_check([FEED], NOW, state=prior, limiter=FastLimiter(), get=get, **NOSLEEP)
    assert out["f1"]["consecutive_failures"] == 21 and out["f1"]["last_ok"] == "2026-11-01T00:00:00Z"


def test_cli_writes_reports_from_state(tmp_path, monkeypatch):
    _setup(tmp_path, monkeypatch, ["2 Global general,Good,Main,https://good.example/rss,2,med,likely,"])
    assert fh.main(["--out", str(tmp_path)]) == 0
    rep = json.loads((tmp_path / "feed_health.json").read_text())
    assert rep["summary"]["feeds_not_checked"] == 1


# ------------------------------------------------------------------ feeds.csv rules

FEEDS = collect.load_feeds(config.ROOT / "feeds.csv")
GNEWS = [f for f in FEEDS if "news.google.com/rss/search" in f["url"]]


# Deliberate topic feeds (not a publisher stand-in). Every item is still attributed to its
# own publisher through Google News's <source>. Anything else must be a site: search.
TOPIC_FEEDS = {"Egypt (via Google News)"}


def test_every_google_news_search_is_publisher_restricted():
    unrestricted = [f["outlet"] + " / " + f["feed"] for f in GNEWS
                    if not collect.expected_domain(f) and f["outlet"] not in TOPIC_FEEDS]
    assert unrestricted == []


# Domains whose names are not obviously the outlet's name.
DOMAIN_OWNER = {"cfr.org": "councilonforeignrelations", "apnews.com": "ap", "dostor.org": "aldestour",
                "english.ahram.org.eg": "ahram", "sis.gov.eg": "stateinformation", "jpost.com": "jerusalempost", "spiegel.de": "derspiegel", "asia.nikkei.com": "nikkeiasia",
                "crisisgroup.org": "internationalcrisisgroup", "nation.africa": "nationafrica",
                "understandingwar.org": "instituteforthestudyofwar"}


def test_google_news_outlet_matches_its_domain():
    # a feed named for one publisher must not search another publisher's domain
    bad = []
    for f in GNEWS:
        dom = collect.expected_domain(f)
        if dom is None:
            continue
        label = re.sub(r"[^a-z0-9]", "", f["outlet"].lower().replace("(via google news)", ""))
        root = DOMAIN_OWNER.get(dom, dom.split(".")[0].replace("-", ""))
        if root not in label and label not in root and root[:4] not in label:
            bad.append((f["outlet"], dom))
    assert bad == [], bad


def test_fact_check_feeds_are_distinct_from_news_feeds():
    fc = [f for f in GNEWS if "fact" in f["feed"].lower() or "fact" in f["outlet"].lower()]
    assert fc, "fact-check feeds should be configured"
    for f in fc:
        q = parse_qs(urlsplit(f["url"]).query)["q"][0].lower()
        assert "fact" in q
    news_urls = {f["url"] for f in GNEWS} - {f["url"] for f in fc}
    assert not (news_urls & {f["url"] for f in fc})


def test_feed_urls_are_unique_and_wellformed():
    urls = [f["url"] for f in FEEDS]
    assert len(urls) == len(set(urls))
    assert all(u.startswith(("http://", "https://")) for u in urls)


def test_google_news_windows_survive_a_missed_day():
    # With retries backed off to once a day, a 1-day window would lose articles for good.
    short = [f["outlet"] for f in GNEWS if re.search(r"when(?::|%3A)(1d|\d+h)\b", f["url"])]
    assert short == []


def test_arabic_publishers_use_an_arabic_edition():
    for f in FEEDS:
        if f["outlet"].startswith("Al-Destour"):
            assert "hl=ar" in f["url"] and "ceid=EG:ar" in f["url"]


def test_no_search_targets_hub_index_pages():
    # '/hub/' pages are indexes, not article URLs, so a site: search on them returns nothing
    assert [f["feed"] for f in GNEWS if "%2Fhub%2F" in f["url"] or "/hub/" in f["url"]] == []


def test_dup_key_ignores_the_and_news():
    mk = lambda o: {"outlet": o, "title": "Same!"}
    assert collect.dup_key(mk("The Guardian")) == collect.dup_key(mk("Guardian (via Google News)"))
    assert collect.dup_key(mk("AP News")) == collect.dup_key(mk("AP"))
    assert collect.dup_key(mk("BBC")) != collect.dup_key(mk("CNN"))


def test_legacy_state_without_newest_item_is_judged_from_daily_counts():
    f = dict(FEED, tier=2)
    legacy = {"last_checked": iso(NOW), "consecutive_failures": 0, "last_ok": iso(NOW), "items_in_feed": 3,
              "new_per_day": {"2026-12-07": 4}}
    assert fh.classify(f, legacy, NOW)[0] == fh.WORKING
    old = dict(legacy, new_per_day={"2026-11-20": 9})
    assert fh.classify(f, old, NOW)[0] == fh.STALE
    empty = dict(legacy, new_per_day={})
    assert fh.classify(f, empty, NOW)[0] == fh.STALE


def test_hostname_source_names_become_the_publisher_name():
    f = dict(FEED, outlet="AFP (via Google News)", url="https://news.google.com/rss/search?q=site%3Aafp.com+when%3A2d")
    xml = rss(gn("afp.com", "Ceasefire talks", "https://news.google.com/rss/articles/Q1",
                 "Mon, 07 Dec 2026 10:00:00 GMT", "https://www.afp.com", "AFP.com"))
    a = collect.parse_feed_full(xml, f, NOW)["articles"][0]
    assert (a["outlet"], a["title"]) == ("AFP", "Ceasefire talks")


def test_empty_but_wellformed_feed_is_reachable_not_broken():
    empty = b'<?xml version="1.0"?><rss version="2.0"><channel><title>t</title></channel></rss>'
    info = collect.parse_feed_full(empty, FEED, NOW)
    assert info["error"] is None and info["empty"] is True
    st = {"last_checked": iso(NOW), "consecutive_failures": 0, "last_ok": iso(NOW), "items_in_feed": 0, "empty": True}
    assert fh.classify(FEED, st, NOW)[0] == fh.STALE
    assert (fh.accessibility(st), fh.freshness(FEED, st, NOW)) == ("Reachable", "Empty")


def test_html_error_page_is_still_not_a_feed():
    assert collect.parse_feed_full(b"<html><body>Blocked</body></html>", FEED, NOW)["error"] is not None


def test_slow_publishers_are_not_stale_just_for_being_slow():
    f = dict(FEED, tier=3)                                    # 96h default
    quiet = {"last_checked": iso(NOW), "consecutive_failures": 0, "last_ok": iso(NOW), "items_in_feed": 5,
             "newest_item": iso(NOW - dt.timedelta(hours=150)), "cadence_hours": 60}   # posts every ~2.5 days
    assert fh.classify(f, quiet, NOW)[0] == fh.WORKING            # limit stretches to 180h
    dead = dict(quiet, newest_item=iso(NOW - dt.timedelta(days=30)))
    assert fh.classify(f, dead, NOW)[0] == fh.STALE               # capped at 14 days
    assert dict(quiet)["cadence_hours"] and fh.stale_limit(f, dict(quiet, cadence_hours=500)) == fh.MAX_STALE_HOURS


def test_access_and_freshness_are_reported_separately():
    f = dict(FEED, tier=1)
    stale = _st(newest_item=iso(NOW - dt.timedelta(days=5)))
    assert (fh.accessibility(stale), fh.freshness(f, stale, NOW)) == ("Reachable", "Stale")
    blocked = _st(consecutive_failures=9, last_error="HTTP 403", last_kind="blocked")
    assert (fh.accessibility(blocked), fh.freshness(f, blocked, NOW)) == ("Blocked", "Unknown")
    assert fh.accessibility({}) == "Not yet checked"
    rec = fh.feed_record(f, stale, NOW)
    assert rec["accessibility"] == "Reachable" and rec["freshness"] == "Stale" and rec["status"] == fh.STALE


def test_cadence_is_measured_from_entry_times():
    xml = rss(*[(f"s{i}", f"https://example.com/{i}", f"Mon, {7 - i:02d} Dec 2026 10:00:00 GMT", "") for i in range(5)])
    assert collect.parse_feed_full(xml, FEED, NOW)["cadence_hours"] == 24.0


def test_recurring_headline_on_different_pages_is_not_collapsed(tmp_path, monkeypatch):
    _setup(tmp_path, monkeypatch, ["2 Global general,WSJ,Main,https://wsj.example/rss,1,high,likely,"])
    xml = rss(("Market Talk Roundup", "https://wsj.example/a", "Mon, 07 Dec 2026 09:00:00 GMT", ""),
              ("Market Talk Roundup", "https://wsj.example/b", "Mon, 07 Dec 2026 10:00:00 GMT", ""))
    assert collect.run(now=NOW, fetcher=lambda f: (f, xml, None)) == 2


def test_google_news_copy_is_only_matched_within_a_few_hours(tmp_path, monkeypatch):
    _setup(tmp_path, monkeypatch, [
        "1 Wires,Reuters (via Google News),a,https://news.google.com/rss/search?q=site%3Areuters.com,1,high,likely,",
        "1 Wires,Reuters (via Google News),b,https://news.google.com/rss/search?q=site%3Areuters.com%2Fworld,1,high,likely,"])
    def feed_xml(link, date):
        return rss(gn("reuters.com", "Weekly column", link, date, "https://www.reuters.com", "Reuters"))
    same = {"a": feed_xml("https://news.google.com/rss/articles/A", "Mon, 07 Dec 2026 09:00:00 GMT"),
            "b": feed_xml("https://news.google.com/rss/articles/B", "Mon, 07 Dec 2026 09:20:00 GMT")}
    pick = lambda m: (lambda f: (f, m["a" if f["feed"] == "a" else "b"], None))
    assert collect.run(now=NOW, fetcher=pick(same)) == 1            # same story, two Google News ids
    (tmp_path / "articles.jsonl").unlink(); (tmp_path / "feed_state.json").unlink()
    later = dict(same, b=feed_xml("https://news.google.com/rss/articles/B", "Sun, 06 Dec 2026 15:00:00 GMT"))
    assert collect.run(now=NOW, fetcher=pick(later)) == 2           # same headline a day apart = a different story


def test_items_in_feed_keeps_its_old_meaning_for_the_digest(tmp_path, monkeypatch):
    _setup(tmp_path, monkeypatch, ["2 Global general,Good,Main,https://good.example/rss,2,med,likely,"])
    xml = rss(("New", "https://good.example/n", "Mon, 07 Dec 2026 10:00:00 GMT", ""),
              ("Old", "https://good.example/o", "Mon, 30 Nov 2026 10:00:00 GMT", ""))
    collect.run(now=NOW, fetcher=lambda f: (f, xml, None))
    st = list(json.loads((tmp_path / "feed_state.json").read_text()).values())[0]
    assert st["items_in_feed"] == 1 and st["entries_in_feed"] == 2     # digest.feed_health reads items_in_feed


def test_same_page_with_different_feed_query_is_one_article(tmp_path, monkeypatch):
    _setup(tmp_path, monkeypatch, [
        "2 Global general,WSJ,Markets,https://wsj.example/a,1,high,likely,",
        "2 Global general,WSJ,US,https://wsj.example/b,1,high,likely,"])
    def xml(q):
        return rss(("Oil rebounds", f"https://wsj.example/business/oil-rebounds-5f3a?mod={q}", "Mon, 07 Dec 2026 09:00:00 GMT", ""))
    assert collect.run(now=NOW, fetcher=lambda f: (f, xml("markets" if f["feed"] == "Markets" else "us"), None)) == 1


def test_script_style_urls_keep_distinct_pages(tmp_path, monkeypatch):
    assert not collect.same_page("https://x.example/article.php?id=1", "https://x.example/article.php?id=2")
    assert not collect.same_page("https://x.example/?p=1", "https://x.example/?p=2")
    assert collect.same_page("https://x.example/news/a-1?x=1", "https://x.example/news/a-1?y=2")


def test_outlet_name_variants_share_one_dup_key():
    mk = lambda o: {"outlet": o, "title": "Oil Prices Pare Gains"}
    assert collect.dup_key(mk("WSJ")) == collect.dup_key(mk("Wall Street Journal"))
    assert collect.dup_key(mk("Bloomberg.com")) == collect.dup_key(mk("Bloomberg"))


def test_402_paywall_is_blocked_by_publisher_not_broken():
    # fetch layer: named blocked, not retried (we never try to get past a paywall)
    get = Scripted(Resp(402))
    r = fetching.fetch_feed(FEED, limiter=FastLimiter(), get=get, **NOSLEEP)
    assert (r["kind"], r["status"], r["attempts"]) == ("blocked", 402, 1) and len(get.calls) == 1
    # health layer: both a fresh state record and a legacy one (last_error only)
    f = dict(FEED, tier=1)
    assert fh.classify(f, _st(consecutive_failures=9, last_error="HTTP 402", last_kind="blocked", last_ok=None), NOW)[0] == fh.BLOCKED
    assert fh.classify(f, _st(consecutive_failures=9, last_error="HTTP 402", last_ok=None), NOW)[0] == fh.BLOCKED
    assert fh.accessibility(_st(consecutive_failures=9, last_error="HTTP 402", last_ok=None, last_checked=iso(NOW))) == "Blocked"
    # other non-success statuses stay Broken
    assert fh.classify(f, _st(consecutive_failures=9, last_error="HTTP 202", last_ok=None), NOW)[0] == fh.BROKEN
