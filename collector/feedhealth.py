"""Feed health: classify every feed, build a report, and optionally probe all feeds live.

    python -m collector.feedhealth                 # report from the stored feed_state.json
    python -m collector.feedhealth --live          # fetch every feed now and test it end to end
    python -m collector.feedhealth --live --state data/feed_state.json   # keep failure history

HTTP 200 is not treated as proof a feed works. A feed is Working only when it parses, has
articles, and its newest article is recent for its polling tier.
"""
import argparse
import datetime as dt
import sys
from concurrent.futures import ThreadPoolExecutor

from . import collect, config, fetching
from .util import iso, load_json, parse_iso, save_json, utcnow

WORKING = "Working"
STALE = "Working but stale"
PARTIAL = "Partially working"
BROKEN = "Broken"
BLOCKED = "Blocked by publisher"
NO_RSS = "No reliable public RSS available"
NOT_CHECKED = "Not yet checked"

ORDER = [WORKING, STALE, PARTIAL, NOT_CHECKED, BLOCKED, BROKEN, NO_RSS]   # best to worst
RANK = {s: i for i, s in enumerate(ORDER)}
OFF_PUBLISHER_SHARE = 0.25      # more than this share of off-domain items = partial
RECENT_OK = dt.timedelta(days=7)


def kind_of(st) -> str:
    """Failure kind. Older state files only have last_error, so fall back to it."""
    k = st.get("last_kind")
    if k and k != "ok":
        return k
    err = (st.get("last_error") or "")
    if err.startswith("HTTP "):
        code = err[5:].split()[0]
        return fetching.http_kind(int(code)) if code.isdigit() else "http_error"
    if err in ("unparseable", "no items"):
        return "not_a_feed"
    if err in ("timeout",) or "Timeout" in err:
        return "timeout"
    return "error" if err else "ok"


MAX_STALE_HOURS = 14 * 24      # however slow a publisher is, two weeks of silence is stale


def stale_limit(feed, st) -> float:
    """Hours of silence tolerated: the tier default, stretched for publishers that are slow by habit."""
    base = config.STALE_HOURS.get(feed["tier"], 36)
    cad = st.get("cadence_hours")
    return min(max(base, 3 * cad), MAX_STALE_HOURS) if cad else base


def accessibility(st) -> str:
    """Can we get the feed at all? Independent of whether it has anything new."""
    if not st or not st.get("last_checked"):
        return "Not yet checked"
    if not st.get("consecutive_failures"):
        return "Reachable"
    return {"blocked": "Blocked", "rate_limited": "Rate limited", "gone": "Not found",
            "not_a_feed": "Not a feed", "not_acceptable": "Not accepted", "timeout": "Unreachable",
            "network": "Unreachable", "server_error": "Server error"}.get(kind_of(st), "Error")


def freshness(feed, st, now) -> str:
    """Is the content recent for this publisher? Only meaningful when the feed is reachable."""
    if accessibility(st) != "Reachable":
        return "Unknown"
    newest = parse_iso(st.get("newest_item"))
    if "newest_item" not in st:
        days = [d for d, c in (st.get("new_per_day") or {}).items() if c > 0]
        if days:
            newest = min(dt.datetime.strptime(max(days), "%Y-%m-%d").replace(tzinfo=dt.timezone.utc)
                         + dt.timedelta(days=1), now)
    if newest is None:
        n = st.get("entries_in_feed", st.get("items_in_feed")) or 0
        return "Undated" if n and st.get("undated", 0) >= n else "Empty"
    return "Fresh" if (now - newest).total_seconds() / 3600 <= stale_limit(feed, st) else "Stale"


def classify(feed, st, now):
    """Return (status, reason) for one feed from its health record."""
    if not st or not st.get("last_checked"):
        return NOT_CHECKED, "never fetched"
    fails = st.get("consecutive_failures", 0)
    last_ok = parse_iso(st.get("last_ok"))
    if fails:
        kind, err = kind_of(st), st.get("last_error")
        recently_ok = bool(last_ok and now - last_ok < RECENT_OK)
        if fails < config.BROKEN_AFTER and last_ok:
            return PARTIAL, f"intermittent: {err} ({fails} in a row)"
        if kind == "rate_limited":
            return (PARTIAL if recently_ok else BLOCKED), f"rate limited ({err})"
        if kind == "blocked":
            return BLOCKED, f"publisher refuses automated access ({err})"
        if kind in ("not_a_feed", "gone", "not_acceptable"):
            return BROKEN, f"{err}: no usable feed at this URL"
        return BROKEN, f"{err}"
    # last fetch succeeded: judge the content
    n = st.get("entries_in_feed", st.get("items_in_feed")) or 0
    newest = parse_iso(st.get("newest_item"))
    estimated = ""
    if "newest_item" not in st:
        # Record written before newest-article tracking existed: estimate from the daily new-article counts.
        days = [d for d, c in (st.get("new_per_day") or {}).items() if c > 0]
        if days:
            last = dt.datetime.strptime(max(days), "%Y-%m-%d").replace(tzinfo=dt.timezone.utc) + dt.timedelta(days=1)
            newest = min(last, now)
        estimated = " (estimated from stored daily counts)"
    off = st.get("off_publisher", 0)
    if n and st.get("off_publisher") and off / max(n, 1) > OFF_PUBLISHER_SHARE:
        return PARTIAL, f"{off} of {n} items came from other publishers (dropped)"
    if st.get("empty") and newest is None:
        return STALE, "feed is reachable and well-formed but holds no items right now"
    if newest is None:
        if n and st.get("undated", 0) >= n:
            return PARTIAL, "articles carry no dates, recency cannot be verified"
        if st.get("empty") or not n:
            return STALE, "feed is reachable and well-formed but holds no items right now"
        return STALE, "no dated articles seen" + estimated
    age_h = (now - newest).total_seconds() / 3600
    limit = stale_limit(feed, st)
    if age_h > limit:
        return STALE, f"newest article is {age_h:.0f}h old (limit {limit}h for tier {feed['tier']})" + estimated
    if st.get("malformed"):
        return WORKING, "XML is malformed but parses"
    return WORKING, ("recency estimated from stored daily counts" if estimated else "")


def feed_record(feed, st, now):
    status, reason = classify(feed, st or {}, now)
    st = st or {}
    newest = parse_iso(st.get("newest_item"))
    return {
        "outlet": feed["outlet"], "feed": feed["feed"], "url": feed["url"], "category": feed["category"],
        "tier": feed["tier"], "id": feed["id"], "status": status, "reason": reason,
        "accessibility": accessibility(st), "freshness": freshness(feed, st, now),
        "typical_gap_hours": st.get("cadence_hours"),
        "http_status": st.get("last_status"), "kind": kind_of(st) if st.get("last_checked") else None,
        "content_type": st.get("content_type"), "format": st.get("format"),
        "last_checked": st.get("last_checked"), "last_ok": st.get("last_ok"),
        "last_failure": st.get("last_failure"), "last_error": st.get("last_error"),
        "consecutive_failures": st.get("consecutive_failures", 0),
        "items_in_feed": st.get("entries_in_feed", st.get("items_in_feed")), "items_recent": st.get("items_recent"),
        "newest_item": st.get("newest_item"),
        "newest_age_hours": round((now - newest).total_seconds() / 3600, 1) if newest else None,
        "off_publisher": st.get("off_publisher", 0), "dup_skipped": st.get("dup_skipped", 0),
        "expected_domain": collect.expected_domain(feed),
        "duplicate_pct": st.get("duplicate_pct"), "duplicate_of": st.get("duplicate_of"),
    }


def outlet_name(feed) -> str:
    return feed["outlet"].replace(" (via Google News)", "").strip()


def build_report(feeds, state, now, source="stored collection state"):
    recs = [feed_record(f, state.get(f["id"]), now) for f in feeds]
    by_outlet = {}
    for r in recs:
        by_outlet.setdefault(outlet_name(r), []).append(r)
    outlets = []
    for name, rs in sorted(by_outlet.items(), key=lambda kv: kv[0].lower()):
        best = min(rs, key=lambda r: RANK[r["status"]])
        status = best["status"]
        if status == BROKEN:
            status = NO_RSS             # every feed for this publisher is dead: no working route
        outlets.append({
            "outlet": name, "status": status, "feeds": len(rs),
            "feeds_working": sum(r["status"] in (WORKING, PARTIAL) and (r["items_recent"] or 0) > 0 for r in rs),
            "last_ok": max((r["last_ok"] for r in rs if r["last_ok"]), default=None),
            "last_error": next((r["last_error"] for r in rs if r["last_error"]), None),
        })
    counts = {s: sum(r["status"] == s for r in recs) for s in ORDER}
    oc = {s: sum(o["status"] == s for o in outlets) for s in ORDER}
    summary = {
        "generated": iso(now), "source": source,
        "feeds_accessible": sum(r["accessibility"] == "Reachable" for r in recs),
        "feeds_fresh": sum(r["freshness"] == "Fresh" for r in recs),
        "feeds_configured": len(recs), "outlets_configured": len(outlets),
        "feeds_working": counts[WORKING],
        "feeds_returning_recent_articles": sum(
            r["status"] in (WORKING, PARTIAL) and (r["items_recent"] or 0) > 0 for r in recs),
        "feeds_stale": counts[STALE], "feeds_partial": counts[PARTIAL],
        "feeds_broken": counts[BROKEN], "feeds_blocked": counts[BLOCKED],
        "feeds_not_checked": counts[NOT_CHECKED],
        "last_successful_collection": max((r["last_ok"] for r in recs if r["last_ok"]), default=None),
        "feed_status_counts": counts, "outlet_status_counts": oc,
    }
    failing = [r for r in recs if r["last_error"]]
    failing.sort(key=lambda r: (RANK[r["status"]], r["outlet"]))
    return {"summary": summary, "outlets": outlets, "feeds": recs, "failures": [
        {k: r[k] for k in ("outlet", "feed", "url", "status", "last_error", "last_failure", "last_ok",
                           "consecutive_failures")} for r in failing]}


def render_markdown(rep) -> str:
    s = rep["summary"]
    L = [f"# Feed health report", "", f"Generated {s['generated']} · source: {s['source']}", "",
         "| Measure | Value |", "|---|---|",
         f"| Feeds configured | {s['feeds_configured']} |",
         f"| Publishers configured | {s['outlets_configured']} |",
         f"| Feeds reachable | {s['feeds_accessible']} |", f"| Feeds with fresh content | {s['feeds_fresh']} |",
         f"| Feeds working | {s['feeds_working']} |",
         f"| Feeds returning recent articles | {s['feeds_returning_recent_articles']} |",
         f"| Stale | {s['feeds_stale']} |", f"| Partially working | {s['feeds_partial']} |",
         f"| Broken | {s['feeds_broken']} |", f"| Blocked by publisher | {s['feeds_blocked']} |",
         f"| Not yet checked | {s['feeds_not_checked']} |",
         f"| Last successful collection | {s['last_successful_collection'] or 'never'} |", ""]
    L += ["## Publishers", "", "| Publisher | Status | Feeds | Feeds delivering | Last OK | Last error |", "|---|---|---|---|---|---|"]
    for o in rep["outlets"]:
        L.append(f"| {o['outlet']} | {o['status']} | {o['feeds']} | {o['feeds_working']} | {o['last_ok'] or ''} | {o['last_error'] or ''} |")
    L += ["", "## Feeds that need attention", "", "| Publisher | Feed | Status | Access | Freshness | Detail | Last OK | Last failure |", "|---|---|---|---|---|---|---|---|"]
    for r in rep["feeds"]:
        if r["status"] != WORKING:
            L.append(f"| {r['outlet']} | {r['feed']} | {r['status']} | {r['accessibility']} | {r['freshness']} | {r['reason']} | {r['last_ok'] or ''} | {r['last_failure'] or ''} |")
    return "\n".join(L) + "\n"


def write_reports(feeds, state, now, out_dir, source="stored collection state"):
    rep = build_report(feeds, state, now, source)
    save_json(out_dir / "feed_health.json", rep)
    (out_dir / "feed_health.md").write_text(render_markdown(rep), encoding="utf-8")
    return rep


# ---------------------------------------------------------------- live probe

def probe(feed, now, limiter=None, get=None, sleep=None):
    """Fetch one feed and run every per-feed check. Returns a health record (state-shaped)."""
    kw = {k: v for k, v in (("limiter", limiter), ("get", get), ("sleep", sleep)) if v is not None}
    res = fetching.fetch_feed(feed, **kw)
    st = {"last_checked": iso(now), "last_status": res["status"], "last_kind": res["kind"],
          "content_type": res["content_type"], "attempts": res["attempts"], "elapsed": res["elapsed"],
          "_articles": []}
    err = res["error"]
    info = None
    if res["content"] is not None:
        try:
            info = collect.parse_feed_full(res["content"], feed, now)
            err = info["error"]
            if err:
                ctype = (res["content_type"] or "").lower()
                head = res["content"][:300].lstrip().lower()
                if "html" in ctype or head.startswith(b"<!doctype html") or head.startswith(b"<html"):
                    err = "HTTP 200 but the body is an HTML page, not a feed"
                    st["last_kind"] = "not_a_feed"
        except Exception as e:
            err = f"parse error: {type(e).__name__}"
    if err:
        st.update(consecutive_failures=config.BROKEN_AFTER, last_error=err, last_failure=iso(now))
        if st["last_kind"] == "ok":
            st["last_kind"] = "not_a_feed"
        return st
    st.update(consecutive_failures=0, last_error=None, last_ok=iso(now), items_in_feed=len(info["articles"]),
              entries_in_feed=info["entries"], items_recent=len(info["articles"]), undated=info["undated"], off_publisher=info["off_publisher"],
              unverified_publisher=info["unverified_publisher"], format=info["format"], malformed=info["bozo"], empty=info["empty"], cadence_hours=info["cadence_hours"],
              newest_item=iso(info["newest"]) if info["newest"] else None, _articles=info["articles"])
    return st


def live_check(feeds, now, state=None, workers=None, **kw):
    state = state or {}
    limiter = kw.pop("limiter", None) or fetching.HostLimiter()
    with ThreadPoolExecutor(max_workers=workers or config.FETCH_WORKERS) as pool:
        results = list(pool.map(lambda f: probe(f, now, limiter=limiter, **kw), feeds))
    # Cross-feed duplicates: same publisher + same headline seen through more than one feed.
    owners = {}
    for f, st in zip(feeds, results):
        for a in st["_articles"]:
            owners.setdefault(collect.dup_key(a), set()).add(f["id"])
    names = {f["id"]: f"{f['outlet']} / {f['feed']}" for f in feeds}
    merged = {}
    for f, st in zip(feeds, results):
        arts = st.pop("_articles")
        shared = [k for k in (collect.dup_key(a) for a in arts) if len(owners[k]) > 1]
        st["duplicate_pct"] = round(100 * len(shared) / len(arts)) if arts else 0
        if shared:
            others = {}
            for k in shared:
                for o in owners[k] - {f["id"]}:
                    others[o] = others.get(o, 0) + 1
            st["duplicate_of"] = names[max(others, key=others.get)]
        prior = state.get(f["id"], {})
        if st.get("last_error"):                 # keep failure history across probes
            st["consecutive_failures"] = max(st["consecutive_failures"], prior.get("consecutive_failures", 0) + 1)
            st["last_ok"] = prior.get("last_ok")
        merged[f["id"]] = st
    return merged


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--live", action="store_true", help="fetch every feed now instead of reading stored state")
    ap.add_argument("--state", help="feed_state.json to merge history from (default: DATA_DIR)")
    ap.add_argument("--out", default=None, help="output directory (default: DATA_DIR)")
    ap.add_argument("--only", help="only feeds whose outlet contains this text")
    args = ap.parse_args(argv)
    now = utcnow()
    feeds = collect.load_feeds()
    if args.only:
        feeds = [f for f in feeds if args.only.lower() in f["outlet"].lower()]
    out = config.pathlib.Path(args.out) if args.out else config.DATA
    out.mkdir(parents=True, exist_ok=True)
    state = load_json(args.state or config.DATA / "feed_state.json", {})
    if args.live:
        state = live_check(feeds, now, state)
    rep = write_reports(feeds, state, now, out, "live probe" if args.live else "stored collection state")
    s = rep["summary"]
    print(f"{s['feeds_configured']} feeds / {s['outlets_configured']} publishers: "
          + ", ".join(f"{k} {v}" for k, v in s["feed_status_counts"].items() if v))
    for r in rep["feeds"]:
        if r["status"] != WORKING:
            print(f"  [{r['status']}] {r['outlet']} / {r['feed']}: {r['reason'] or r['last_error'] or ''} "
                  f"(http {r['http_status']}, items {r['items_in_feed']}, newest {r['newest_item']}) {r['url']}")
    print(f"wrote {out/'feed_health.json'} and {out/'feed_health.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
