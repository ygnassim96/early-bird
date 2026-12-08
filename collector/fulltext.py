"""Fetch fuller article text for the articles about to be summarised.

Stored article text is cut at TEXT_CHARS (1000) and is empty for about 4 in 10 articles, so a summary
built from it sees only the opening of each story. For the top clusters we fetch more, within a time
budget. Paywalled outlets are never fetched (enrich.fetch_text refuses them; nothing here bypasses a paywall)
and every failure just leaves the article as it was."""
import time
from concurrent.futures import ThreadPoolExecutor

from . import config


def _paywalled(url):
    from .util import domain_of

    dom = domain_of(url)
    return any(dom == d or dom.endswith("." + d) for d in config.PAYWALLED_DOMAINS)


def _url(m):
    return m.get("real_url") or m["url"]


def pick(members, k):
    """Up to k members worth fetching: one per outlet, skipping paywalled and undecoded Google News links,
    those with the least stored text first."""
    cands = [m for m in members
             if "news.google.com" not in _url(m) and not _paywalled(_url(m)) and not m.get("full_text")]
    cands.sort(key=lambda m: len(m.get("text") or ""))
    seen, out = set(), []
    for m in cands:
        if m["outlet"] in seen:
            continue
        seen.add(m["outlet"])
        out.append(m)
        if len(out) >= k:
            break
    return out


def fetch_all(member_lists, per_cluster=None, chars=None, budget_s=None, workers=None, fetcher=None):
    """Add m["full_text"] to chosen members of each cluster. Returns {"tried", "gained", "timed_out"}."""
    per_cluster = config.FULLTEXT_PER_CLUSTER if per_cluster is None else per_cluster
    chars = chars or config.FULLTEXT_CHARS
    budget_s = config.FULLTEXT_BUDGET_S if budget_s is None else budget_s
    workers = workers or config.FULLTEXT_WORKERS
    stats = {"tried": 0, "gained": 0, "timed_out": 0}
    if per_cluster <= 0:
        return stats
    if fetcher is None:
        from . import enrich
        fetcher = enrich.fetch_text
    jobs = [m for members in member_lists for m in pick(members, per_cluster)]
    deadline = time.monotonic() + budget_s

    def job(m):
        if time.monotonic() > deadline:
            stats["timed_out"] += 1
            return
        stats["tried"] += 1
        try:
            text = fetcher(_url(m), chars)
        except Exception:
            return
        if text and len(text) > len(m.get("text") or ""):
            m["full_text"] = text
            stats["gained"] += 1

    with ThreadPoolExecutor(max_workers=workers) as ex:
        list(ex.map(job, jobs))
    if fetcher.__module__.endswith("enrich"):
        try:
            from . import enrich
            enrich.close_browser()
        except Exception:
            pass
    return stats
