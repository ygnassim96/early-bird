"""Stage 1: fetch the RSS feeds that are due and add new articles to data/articles.jsonl."""
import argparse
import csv
import datetime as dt
import hashlib
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import parse_qs, urlsplit

import feedparser

from . import config, fetching
from .util import (article_id, canonical_url, iso, load_json, load_jsonl, parse_iso,
                   save_json, save_jsonl, strip_html, utcnow)


def load_feeds(path=None):
    feeds = []
    with open(path or config.FEEDS_CSV, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if not row.get("url"):
                continue
            row["id"] = hashlib.sha1(row["url"].encode()).hexdigest()[:10]
            row["tier"] = int(row.get("poll_tier") or 2)
            feeds.append(row)
    return feeds


def is_due(feed, st, now) -> bool:
    if not st or not st.get("last_checked"):
        return True
    base = config.TIER_MINUTES.get(feed["tier"], 240)
    fails = st.get("consecutive_failures", 0)
    # Back off on feeds that keep failing, up to once a day.
    minutes = base if fails < 3 else min(1440, base * 2 ** min(fails - 2, 4))
    last = parse_iso(st["last_checked"])
    return (now - last).total_seconds() >= (minutes - 5) * 60


def entry_time(e):
    for k in ("published_parsed", "updated_parsed"):
        t = e.get(k)
        if t:
            return dt.datetime(*t[:6], tzinfo=dt.timezone.utc)
    return None


HOSTNAME_RE = re.compile(r"(?:www\.)?[\w-]+(?:\.[\w-]+)+", re.I)
SITE_RE = re.compile(r"(?:^|\s)site:([A-Za-z0-9.-]+)", re.I)


def expected_domain(feed):
    """Publisher domain a Google News `site:` search is restricted to, else None."""
    if "news.google.com" not in feed["url"]:
        return None
    q = parse_qs(urlsplit(feed["url"]).query).get("q", [""])[0]
    m = SITE_RE.search(q)
    if not m:
        return None
    d = m.group(1).lower()
    return d[4:] if d.startswith("www.") else d


def host_matches(href, domain) -> bool:
    host = urlsplit(href or "").netloc.lower().split(":")[0]
    host = host[4:] if host.startswith("www.") else host
    return bool(host) and (host == domain or host.endswith("." + domain))


def parse_feed_full(content: bytes, feed: dict, now: dt.datetime) -> dict:
    """Parse feed XML and report both the articles and what the feed itself looks like."""
    parsed = feedparser.parse(content)
    info = {"articles": [], "error": None, "entries": len(parsed.entries), "newest": None,
            "format": parsed.version or None, "bozo": bool(parsed.bozo), "undated": 0,
            "off_publisher": 0, "unverified_publisher": 0, "expected_domain": expected_domain(feed)}
    info["empty"] = False
    info["cadence_hours"] = None
    if not parsed.entries:
        if parsed.version and not parsed.bozo:
            info["empty"] = True            # a well-formed feed with nothing in it right now: reachable, not broken
        else:
            info["error"] = "unparseable" if parsed.bozo else "no items"
        return info
    is_gnews = "news.google.com" in feed["url"]
    expected = info["expected_domain"]
    times = sorted((t for t in (entry_time(e) for e in parsed.entries) if t), reverse=True)[:12]
    if len(times) >= 3:                     # typical hours between articles, for judging freshness
        gaps = sorted((a - b).total_seconds() / 3600 for a, b in zip(times, times[1:]))
        info["cadence_hours"] = round(gaps[len(gaps) // 2], 1)
    cutoff = now - dt.timedelta(hours=config.RETAIN_HOURS)
    for e in parsed.entries:
        link = (e.get("link") or "").strip()
        title = strip_html(e.get("title") or "", 300)
        if not link or not title:
            continue
        t = entry_time(e)
        if t and t > now + dt.timedelta(hours=6):
            t = now
        if t is None:
            info["undated"] += 1
        elif info["newest"] is None or t > info["newest"]:
            info["newest"] = t
        if t and t < cutoff:
            continue
        outlet = feed["outlet"]
        if is_gnews:
            src = e.get("source") or {}
            if expected:
                # A publisher-restricted search must only yield that publisher's articles.
                href = src.get("href")
                if not href:
                    info["unverified_publisher"] += 1
                elif not host_matches(href, expected):
                    info["off_publisher"] += 1
                    continue
            if src.get("title"):
                outlet = src["title"]
                if expected and HOSTNAME_RE.fullmatch(outlet):
                    # Google sometimes names the source by hostname ("AFP.com"): use the publisher's name
                    title = title[: -(len(outlet) + 3)] if title.endswith(" - " + outlet) else title
                    outlet = feed["outlet"].replace(" (via Google News)", "").strip()
                if title.endswith(" - " + outlet):
                    title = title[: -(len(outlet) + 3)]
        info["articles"].append({
            "id": article_id(link),
            "url": link,
            "title": title,
            "outlet": outlet,
            "feed_id": feed["id"],
            "category": feed["category"],
            "note": feed.get("notes", ""),
            "published": iso(t) if t else None,
            "first_seen": iso(now),
            "summary": strip_html(e.get("summary") or e.get("description") or "", 500),
        })
    return info


def parse_feed_bytes(content: bytes, feed: dict, now: dt.datetime):
    """Turn raw feed XML into article dicts. Returns (articles, error)."""
    info = parse_feed_full(content, feed, now)
    return info["articles"], info["error"]


OUTLET_ALIASES = {"wsj": "wallstreetjournal", "nyt": "newyorktimes", "wapo": "washingtonpost",
                  "ft": "financialtimes", "scmp": "southchinamorningpost"}
_NON_ALNUM = re.compile(r"[^0-9a-z\u0080-\uffff]+")


def dup_key(a: dict) -> str:
    """Same outlet + same headline = same story, whichever feed it arrived through."""
    name = a["outlet"].lower().replace("(via google news)", "").strip()
    name = re.sub(r"^the\s+|\s+news$", "", name)       # "The Guardian" == "Guardian", "AP News" == "AP"
    name = re.sub(r"\.(com|org|net|eu|co\.uk|gov\.eg)$", "", name)    # "Bloomberg.com" == "Bloomberg"
    outlet = OUTLET_ALIASES.get(_NON_ALNUM.sub("", name), _NON_ALNUM.sub("", name))
    return outlet + "|" + _NON_ALNUM.sub("", a["title"].lower())


SAME_STORY_WINDOW = dt.timedelta(hours=3)


def is_gnews_url(url: str) -> bool:
    return "news.google.com" in url


SCRIPT_PATH = re.compile(r"\.(php|aspx?|jsp|cfm|cgi)$", re.I)


def same_page(u1: str, u2: str) -> bool:
    """Same host and path, ignoring the query. Not used for script-style URLs, where the query picks the page."""
    a, b = urlsplit(u1), urlsplit(u2)
    path = a.path.rstrip("/")
    return (a.netloc.lower() == b.netloc.lower() and path == b.path.rstrip("/")
            and path.count("/") >= 2 and not SCRIPT_PATH.search(path))


def find_duplicate(a, candidate_ids, articles):
    """Id of an already-stored copy of the same story, or None.

    Same outlet and headline is not enough: columns like "Market Talk" or "Live updates" reuse
    one headline for different pages. Two direct links with different URLs are therefore always
    kept. A Google News link is matched to another copy only if both were published within
    a few hours of each other (the same story arrives with the same timestamp).
    """
    ta = parse_iso(a.get("published"))
    for cid in candidate_ids:
        c = articles.get(cid)
        if c is None:
            continue
        if not is_gnews_url(c["url"]) and not is_gnews_url(a["url"]):
            if same_page(a["url"], c["url"]):       # same page, differing only by a feed-source query (?mod=, ?maca=)
                return cid
            continue
        tc = parse_iso(c.get("published"))
        if ta and tc and abs(ta - tc) > SAME_STORY_WINDOW:
            continue
        return cid
    return None


def fetch(feed):
    """Default fetcher. Never raises; the detailed result rides along on feed["_fetch"]."""
    res = fetching.fetch_feed(feed)
    feed["_fetch"] = res
    return feed, res["content"], res["error"]


def _safe_fetch(fetcher, feed):
    try:
        return fetcher(feed)
    except Exception as e:                       # one bad feed must not stop the run
        return feed, None, f"internal: {type(e).__name__}"


def record_fetch(st, feed, now):
    """Copy transport details from the fetch into the feed's health record."""
    f = feed.get("_fetch") or {}
    st["last_status"] = f.get("status")
    st["last_kind"] = f.get("kind")
    st["attempts"] = f.get("attempts")
    st["content_type"] = f.get("content_type")
    st["elapsed"] = f.get("elapsed")


def run(force=False, now=None, fetcher=fetch):
    now = now or utcnow()
    config.DATA.mkdir(parents=True, exist_ok=True)
    feeds = load_feeds()
    state = load_json(config.DATA / "feed_state.json", {})
    articles = {a["id"]: a for a in load_jsonl(config.DATA / "articles.jsonl")}
    seen_keys = {}
    for a in articles.values():
        seen_keys.setdefault(dup_key(a), []).append(a["id"])

    due = [f for f in feeds if force or is_due(f, state.get(f["id"]), now)]
    print(f"{len(feeds)} feeds, {len(due)} due")
    with ThreadPoolExecutor(max_workers=config.FETCH_WORKERS) as pool:
        results = list(pool.map(lambda f: _safe_fetch(fetcher, f), due))

    today = now.strftime("%Y-%m-%d")
    new_total = ok = failed = dup_total = 0
    for feed, content, err in results:
        st = state.setdefault(feed["id"], {"consecutive_failures": 0, "new_per_day": {}})
        st["last_checked"] = iso(now)
        record_fetch(st, feed, now)
        info = None
        if content is not None:
            try:
                info = parse_feed_full(content, feed, now)
                err = info["error"]
            except Exception as e:               # malformed feed: record it, keep going
                err = f"parse error: {type(e).__name__}"
        if err:
            st["consecutive_failures"] = st.get("consecutive_failures", 0) + 1
            st["fail_runs"] = st.get("fail_runs", 0) + 1
            st["last_error"] = err
            st["last_failure"] = iso(now)
            failed += 1
            print(f"  FAIL {feed['outlet']} / {feed['feed']}: {err}")
            continue
        ok += 1
        st["consecutive_failures"] = 0
        st["ok_runs"] = st.get("ok_runs", 0) + 1
        st["last_error"] = None
        st["last_ok"] = iso(now)
        items = info["articles"]
        st["items_in_feed"] = len(items)          # unchanged meaning: items inside the retention window (digest reads this)
        st["entries_in_feed"] = info["entries"]   # everything the feed currently lists
        st["items_recent"] = len(items)
        st["newest_item"] = iso(info["newest"]) if info["newest"] else st.get("newest_item")
        st["undated"] = info["undated"]
        st["empty"] = info["empty"]
        st["cadence_hours"] = info["cadence_hours"]
        st["off_publisher"] = info["off_publisher"]
        st["unverified_publisher"] = info["unverified_publisher"]
        st["format"] = info["format"]
        st["malformed"] = info["bozo"]
        new = dups = 0
        for a in items:
            if a["id"] in articles:
                continue
            key = dup_key(a)
            prior = find_duplicate(a, seen_keys.get(key, []), articles)
            if prior is not None:
                old = articles[prior]
                # Prefer the publisher's own link over a Google News redirect, if not yet tagged.
                if is_gnews_url(old["url"]) and not is_gnews_url(a["url"]) and not old.get("tagged"):
                    del articles[prior]
                    seen_keys[key].remove(prior)
                    articles[a["id"]] = a
                    seen_keys[key].append(a["id"])
                dups += 1                           # same story: not a new article
                continue
            articles[a["id"]] = a
            seen_keys.setdefault(key, []).append(a["id"])
            new += 1
        st["dup_skipped"] = dups
        dup_total += dups
        st["new_per_day"][today] = st["new_per_day"].get(today, 0) + new
        # keep two weeks of daily counts
        for d in sorted(st["new_per_day"])[:-14]:
            del st["new_per_day"][d]
        new_total += new

    # Drop anything older than the retention window.
    cutoff = now - dt.timedelta(hours=config.RETAIN_HOURS)
    kept = []
    for a in articles.values():
        t = parse_iso(a.get("published")) or parse_iso(a.get("first_seen"))
        if t is None or t >= cutoff:
            kept.append(a)
    kept.sort(key=lambda a: a.get("published") or a["first_seen"], reverse=True)

    save_jsonl(config.DATA / "articles.jsonl", kept)
    save_json(config.DATA / "feed_state.json", state)
    try:                                         # reporting must never fail the collection
        from . import feedhealth
        feedhealth.write_reports(feeds, state, now, config.DATA)
    except Exception as e:
        print(f"health report skipped: {type(e).__name__}: {e}")
    print(f"fetched ok={ok} failed={failed}; new articles={new_total}; duplicates skipped={dup_total}; stored={len(kept)}")
    return new_total


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="check every feed regardless of schedule")
    args = ap.parse_args()
    run(force=args.force)
    sys.exit(0)
