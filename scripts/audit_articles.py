"""Audit a collected articles.jsonl: duplicates, publisher attribution, Google News links.

    python scripts/audit_articles.py scratch/articles.jsonl [--decode-sample 40]

Read-only. Prints lines starting with AUDIT and writes audit.json next to the input.
"""
import argparse
import collections
import json
import random
import re
import sys
from pathlib import Path
from urllib.parse import urlsplit

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from collector import collect, config  # noqa: E402
from collector.util import load_jsonl  # noqa: E402

NORM = re.compile(r"[^0-9a-z\u0080-￿]+")


def say(*a):
    print("AUDIT", *a)


def host(url):
    h = urlsplit(url).netloc.lower().split(":")[0]
    return h[4:] if h.startswith("www.") else h


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("articles")
    ap.add_argument("--decode-sample", type=int, default=0)
    args = ap.parse_args()
    arts = load_jsonl(Path(args.articles))
    feeds = {f["id"]: f for f in collect.load_feeds()}
    out = {"articles": len(arts)}
    say(f"articles={len(arts)} outlets={len({a['outlet'] for a in arts})}")

    # 1. duplicate stories
    by_key = collections.defaultdict(list)
    by_title = collections.defaultdict(list)
    by_url = collections.defaultdict(list)
    for a in arts:
        by_key[collect.dup_key(a)].append(a)
        by_title[NORM.sub("", a["title"].lower())].append(a)
        by_url[a["url"].split("?")[0].split("#")[0].rstrip("/")].append(a)
    same_outlet = [v for v in by_key.values() if len(v) > 1]
    gn = lambda x: "news.google.com" in x["url"]
    benign = [v for v in same_outlet if not any(gn(x) for x in v)]      # different direct pages with one headline: kept on purpose
    suspect = []
    for v in same_outlet:
        if not any(gn(x) for x in v):
            continue
        ts = [collect.parse_iso(x.get("published")) for x in v]
        ts = [t for t in ts if t]
        if len(ts) < len(v) or max(ts) - min(ts) <= collect.SAME_STORY_WINDOW:
            suspect.append(v)
    out["dup_groups_direct_only_kept_by_design"] = len(benign)
    out["dup_groups_involving_google_news_within_window"] = len(suspect)
    say(f"DUP same outlet + same headline, all direct links with different URLs (kept on purpose): {len(benign)}")
    say(f"DUP same outlet + same headline, involving a Google News link within {collect.SAME_STORY_WINDOW} (should be 0): {len(suspect)}")
    for v in suspect[:10]:
        say("  suspect", [(x["outlet"], x["published"], x["url"][:60]) for x in v][:3])
    url_dups = [v for v in by_url.values() if len(v) > 1]
    cross = [v for v in by_title.values() if len({collect.dup_key(x).split("|")[0] for x in v}) > 1]
    out["dup_same_outlet_same_headline"] = len(same_outlet)
    out["dup_same_url"] = len(url_dups)
    out["same_headline_different_outlets"] = len(cross)
    say(f"DUP same outlet + same headline: {len(same_outlet)} groups")
    say(f"DUP same URL (query stripped): {len(url_dups)} groups")
    say(f"DUP same headline across different outlets (wire copy or syndication): {len(cross)} groups")
    for v in benign[:6]:
        say("  kept-by-design", v[0]["title"][:60], [x["url"][-40:] for x in v][:3])
    for v in url_dups[:8]:
        say("  same-url", [(x["outlet"], x["url"][:90]) for x in v][:3])
    for v in sorted(cross, key=len, reverse=True)[:12]:
        say("  cross-sample", len(v), v[0]["title"][:70], sorted({x["outlet"] for x in v})[:5])

    # 2. attribution
    hostname_like = [a for a in arts if collect.HOSTNAME_RE.fullmatch(a["outlet"])]
    out["hostname_named_outlets"] = len(hostname_like)
    say(f"ATTR outlets that are bare hostnames: {len(hostname_like)}", collections.Counter(a["outlet"] for a in hostname_like).most_common(8))
    gnews_site = collections.defaultdict(collections.Counter)
    for a in arts:
        f = feeds.get(a["feed_id"])
        if f and collect.expected_domain(f):
            gnews_site[f["outlet"] + " / " + f["feed"]][a["outlet"]] += 1
    multi = {k: v for k, v in gnews_site.items() if len(v) > 1}
    out["site_feeds_with_multiple_outlet_names"] = len(multi)
    say(f"ATTR publisher-restricted feeds: {len(gnews_site)}; with more than one outlet name: {len(multi)}")
    for k, v in sorted(multi.items())[:25]:
        say("  ", k, dict(v.most_common(5)))
    off = []
    for a in arts:
        f = feeds.get(a["feed_id"])
        if f and f["url"].startswith("http") and "news.google.com" not in f["url"]:
            if a["outlet"] != f["outlet"]:
                off.append(a)
    out["direct_feed_outlet_mismatch"] = len(off)
    say(f"ATTR direct-feed articles whose outlet differs from the feed's outlet: {len(off)}")
    hosts = collections.defaultdict(collections.Counter)
    for a in arts:
        f = feeds.get(a["feed_id"])
        if f and "news.google.com" not in f["url"] and "news.google.com" not in a["url"]:
            hosts[f["outlet"] + " / " + f["feed"]][host(a["url"])] += 1
    many = {k: v for k, v in hosts.items() if len(v) > 3}
    say(f"ATTR direct feeds linking to more than 3 different hosts: {len(many)}")
    for k, v in list(many.items())[:12]:
        say("  ", k, dict(v.most_common(4)))

    # 3. Google News links
    g = [a for a in arts if "news.google.com" in a["url"]]
    direct_outlets = {collect.dup_key({"outlet": f["outlet"], "title": ""}).split("|")[0]
                      for f in feeds.values() if "news.google.com" not in f["url"]}
    both = [a for a in g if collect.dup_key(a).split("|")[0] in direct_outlets]
    out["google_news_links"] = len(g)
    out["google_news_links_from_outlets_that_also_have_a_direct_feed"] = len(both)
    say(f"GNEWS stored with a Google News link: {len(g)} of {len(arts)} ({100 * len(g) // max(len(arts), 1)}%)")
    say(f"GNEWS of those, from outlets that also have a direct feed: {len(both)}")
    say(f"GNEWS decoded already (real_url present): {sum(1 for a in g if a.get('real_url'))}; decode budget per enrich run: {config.MAX_GNEWS_DECODE_PER_RUN}")
    c = collections.Counter(a["outlet"] for a in g)
    say("GNEWS top outlets", c.most_common(10))

    if args.decode_sample and g:
        from collector import enrich
        random.seed(7)
        sample = random.sample(g, min(args.decode_sample, len(g)))
        ok = bad = mism = 0
        mism_s = []
        for a in sample:
            real = enrich.resolve_google(a["url"])
            if not real:
                bad += 1
                continue
            ok += 1
            f = feeds.get(a["feed_id"])
            dom = collect.expected_domain(f) if f else None
            if dom and not collect.host_matches(real, dom):
                mism += 1
                mism_s.append((a["outlet"], real[:80], dom))
        out["decode_sample"] = {"tried": len(sample), "decoded": ok, "failed": bad, "domain_mismatch": mism}
        say(f"DECODE sample {len(sample)}: decoded={ok} failed={bad} landed on a different publisher than the search's domain={mism}")
        for m in mism_s[:10]:
            say("  mismatch", m)
    (Path(args.articles).parent / "audit.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
