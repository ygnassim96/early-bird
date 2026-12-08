"""Stage 3: group the last day's tagged articles into stories, rank them, summarise the top ones,
and write digest.json, digest_top.md and feed_health.json."""
import datetime as dt
import math
import re

import numpy as np

from . import brief_files, config, fulltext, gemini, grouping, verify
from .collect import load_feeds
from .util import iso, load_json, load_jsonl, parse_iso, save_json, utcnow

# Read real article text, not just the one-sentence tag summary, so the cluster
# synthesis actually draws on what the decoder/browser-fallback fixes (2026-11-07)
# now give us: full text for a majority of articles instead of a 30-word stub.
SUMMARY_PROMPT = """You are an intelligence analyst. The items below come from different outlets and appear to cover the same story.
Each item includes as much of the article's actual text as was available -- read it, don't just skim the headlines.
Return one JSON object with these fields and nothing else:
- headline: neutral factual headline, at most 14 words
- summary: 3 to 5 sentences with the concrete facts (who, what, numbers, when, where). Draw on the article text, not just the headlines. Use only what is in the items below -- never invent a fact, figure, name or quote. If outlets give different numbers, give each and say which outlet reported it. If something is reported by only one outlet, say so ("according to X").
- key_facts: 3 to 6 short strings, each a single specific fact, figure, or named detail pulled from the article text that a summary this short would otherwise drop (an exact number, a direct quote, a date, a named official's statement). Skip this field (empty array) if the items don't have enough real text to support it.
- fact_sources: for each key_fact, in the same order, the item numbers [1], [2]... it comes from, as an array of integers, e.g. [[1,3],[2]]. List every item that states it.
- region: e.g. "United States", "Middle East", "Europe", "Asia-Pacific", "Africa", "Latin America", "Global"
- topic: one of politics, international, business, technology, health, science, environment, security, society
- coherent: true if all items are about the same event, false if they are mixed
- outlet_disagreement: one sentence if outlets, especially state-run or partisan ones, frame or report it differently, otherwise an empty string

Items:
{items}
"""


def embed_text(a) -> str:
    parts = [a["title"], a.get("ai_summary") or a.get("summary") or ""]
    if a.get("entities"):
        parts.append(", ".join(a["entities"]))
    return ". ".join(p for p in parts if p)


def cluster_vectors(vectors: np.ndarray) -> np.ndarray:
    """Group similar articles. Returns a label per article; -1 means 'not part of a group'."""
    from sklearn.cluster import HDBSCAN

    v = np.asarray(vectors, dtype=np.float32)
    v = v / np.clip(np.linalg.norm(v, axis=1, keepdims=True), 1e-9, None)  # cosine ~ euclidean on unit vectors
    if len(v) < 3:
        return -np.ones(len(v), dtype=int)
    model = HDBSCAN(min_cluster_size=2, min_samples=1, cluster_selection_method="leaf",
                    cluster_selection_epsilon=0.0, max_cluster_size=40, copy=True)
    return model.fit_predict(v)


def score_cluster(members, now) -> float:
    n = len(members)
    outlets = len({m["outlet"] for m in members})
    cats = len({m["category"] for m in members})
    urg = sum(0.5 for m in members if m.get("urgency") == "breaking") + \
        sum(0.25 for m in members if m.get("urgency") == "developing")
    last = max((parse_iso(m.get("published")) or parse_iso(m["first_seen"]) for m in members))
    age_h = max(0.0, (now - last).total_seconds() / 3600)
    recency = max(0.0, 1 - age_h / config.DIGEST_HOURS)
    return round(2.0 * math.log1p(outlets) + math.log1p(n) + 0.4 * math.log1p(cats) + min(urg, 2.0) + recency, 3)


def link_of(a) -> str:
    return a.get("real_url") or a["url"]


def member_view(a):
    return {
        "title": a["title"], "url": link_of(a), "outlet": a["outlet"],
        "published": a.get("published"), "note": a.get("note", ""),
        "summary": a.get("ai_summary") or a.get("summary", ""),
    }


def _item_text(m, chars=None):
    """The best material we have for this article: fetched full text if we got it, else the stored
    extract (cut at TEXT_CHARS), else the short tag-time summary for articles that are paywalled or
    otherwise textless."""
    chars = chars or config.SUMMARY_ITEM_CHARS
    text = (m.get("full_text") or m.get("text") or "").strip()
    if text:
        return text[:chars]
    return m.get("ai_summary") or m.get("summary", "")


_JUNK = re.compile(r"^(latest news|.*\bnews bulletin\b.*|[\w .&-]+ \+ [\w .&-]+ news|\d+[A-Za-z]*\.[A-Za-z]+)$", re.I)


def is_junk_title(title) -> bool:
    """Section pages, tickers and bulletin pages that arrive as 'articles' ("Italy", "Illinois", "247AJPY.JPx")."""
    t = (title or "").strip()
    return len(t.split()) < 2 or bool(_JUNK.match(t))


def summary_items(members):
    """What Gemini is shown for one cluster: [{n, outlet, title, text}]. Up to 8 articles, each with as much
    real text as we have, within SUMMARY_TOTAL_CHARS overall."""
    items, used = [], 0
    for m in members[:8]:
        text = _item_text(m)
        room = config.SUMMARY_TOTAL_CHARS - used
        if room <= 0:
            break
        text = text[:room]
        used += len(text)
        label = f"{m['outlet']}{' (' + m['note'] + ')' if m.get('note') else ''}"
        items.append({"n": len(items) + 1, "outlet": m["outlet"], "label": label, "title": m["title"], "text": text})
    return items


def summarise(members):
    items = "\n\n".join(f"[{i['n']}] [{i['label']}] {i['title']}\n{i['text']}" for i in summary_items(members))
    return gemini.generate_json(SUMMARY_PROMPT.format(items=items))


def build_clusters(articles, labels, now):
    groups = {}
    singles = []
    for a, lab in zip(articles, labels):
        if lab == -1:
            singles.append(a)
        else:
            groups.setdefault(int(lab), []).append(a)
    clusters = []
    for lab, members in groups.items():
        members.sort(key=lambda m: m.get("published") or m["first_seen"], reverse=True)
        clusters.append({"members": members, "score": score_cluster(members, now)})
    clusters.sort(key=lambda c: c["score"], reverse=True)
    singles.sort(key=lambda a: (score_cluster([a], now)), reverse=True)
    return clusters, singles


def feed_health(feeds, state, now):
    rows = []
    for f in feeds:
        st = state.get(f["id"], {})
        days = st.get("new_per_day", {})
        today = now.strftime("%Y-%m-%d")
        full = [n for d, n in days.items() if d != today]
        rows.append({
            "id": f["id"], "category": f["category"], "outlet": f["outlet"], "feed": f["feed"], "url": f["url"],
            "confidence": f.get("confidence"),
            "status": "never checked" if not st.get("last_checked") else ("failing" if st.get("consecutive_failures", 0) else "ok"),
            "last_error": st.get("last_error"), "last_ok": st.get("last_ok"),
            "items_in_feed": st.get("items_in_feed"),
            "avg_new_per_day": round(sum(full) / len(full), 1) if full else None,
        })
    return rows


def write_markdown(path, digest):
    lines = [f"# Daily digest — generated {digest['generated_at']}", "",
             f"Articles considered: {digest['stats']['articles_considered']} · outlets: {digest['stats']['outlets']} · "
             f"stories: {digest['stats']['clusters_total']}", ""]
    for i, c in enumerate(digest["clusters"][:40], 1):
        lines.append(f"## {i}. {c['headline']}  [{c.get('region', '')} · {c.get('topic', '')}]")
        lines.append(f"{c['n_articles']} articles from {c['n_outlets']} outlets: {', '.join(c['outlets'][:8])}")
        lines.append("")
        lines.append(c["summary"])
        for kf in c.get("key_facts", []):
            lines.append(f"- {kf}")
        if c.get("outlet_disagreement"):
            lines.append(f"Framing: {c['outlet_disagreement']}")
        for a in c["articles"][:4]:
            lines.append(f"- {a['outlet']}: {a['url']}")
        lines.append("")
    lines.append("## Radar candidates (single-source items)")
    for r in digest["radar"][:30]:
        lines.append(f"- {r['outlet']}: {r['title']} — {r['url']}")
    path.write_text("\n".join(lines), encoding="utf-8")


def run(now=None, embedder=None, summariser=None):
    now = now or utcnow()
    embedder = embedder or gemini.embed
    summariser = summariser or summarise
    allarts = load_jsonl(config.DATA / "articles.jsonl")
    cutoff = now - dt.timedelta(hours=config.DIGEST_HOURS)

    def when(a):
        return parse_iso(a.get("published")) or parse_iso(a["first_seen"])

    arts = [a for a in allarts
            if a.get("tagged") and a.get("hard_news", True)
            and a.get("topic") not in config.EXCLUDE_TOPICS and not is_junk_title(a.get("title"))
            and when(a) >= cutoff]
    print(f"{len(arts)} usable articles of {len(allarts)} stored")
    if not arts:
        print("nothing to digest")
        return None

    vectors = np.array(embedder([embed_text(a) for a in arts]))
    labels = cluster_vectors(vectors)
    regroup = {}
    if config.REGROUP:
        try:
            labels, regroup = grouping.refine(
                arts, labels, hard=config.GROUP_MERGE_HARD, soft=config.GROUP_MERGE_SOFT,
                max_size=config.GROUP_MAX_SIZE, eject_below=config.GROUP_EJECT_BELOW, rare_df=config.GROUP_RARE_DF)
            print(f"regroup: {regroup}")
        except Exception as e:     # the embedding clusters are still usable
            print(f"regroup failed, keeping the raw clusters: {type(e).__name__}: {e}")
    clusters, singles = build_clusters(arts, labels, now)

    top = clusters[: config.MAX_CLUSTERS]
    ft = {}
    try:
        ft = fulltext.fetch_all([c["members"] for c in top[: config.SUMMARISE_TOP]])
        print(f"full text: {ft}")
    except Exception as e:
        print(f"full text fetch failed, using stored text: {type(e).__name__}: {e}")

    out_clusters = []
    dropped = []
    for rank, c in enumerate(clusters[: config.MAX_CLUSTERS]):
        members = c["members"]
        info = {"headline": members[0]["title"], "summary": members[0].get("ai_summary", ""),
                "key_facts": [],
                "region": members[0].get("geography", ""), "topic": members[0].get("topic", ""),
                "coherent": True, "outlet_disagreement": ""}
        check = None
        if rank < config.SUMMARISE_TOP:
            for attempt in (1, 2):
                try:
                    got = summariser(members)
                except Exception as e:  # keep going with the fallback text
                    print(f"summary failed for cluster {rank}: {type(e).__name__}")
                    break
                info.update({k: v for k, v in got.items() if k in info or k == "fact_sources"})
                # Gemini says the items are not all one story: drop the article that fits worst and ask once more.
                if info.get("coherent") is False and attempt == 1 and len(members) >= 3:
                    weak = grouping.weakest_member(members)
                    if weak is not None:
                        dropped.append(members.pop(weak))
                        info["coherent"] = True
                        continue
                break
            try:
                check = verify.check(info, summary_items(members))
            except Exception as e:
                print(f"verification failed for cluster {rank}: {type(e).__name__}")
        info.pop("fact_sources", None)
        entities = []
        for m in members:
            for e in m.get("entities", []):
                if e not in entities:
                    entities.append(e)
        times = [when(m) for m in members]
        out_clusters.append({
            "rank": rank + 1, "score": c["score"], **info,
            "n_articles": len(members), "n_outlets": len({m["outlet"] for m in members}),
            "outlets": sorted({m["outlet"] for m in members}),
            "first_published": iso(min(times)), "last_published": iso(max(times)),
            "entities": entities[:8],
            "single_outlet": len({m["outlet"] for m in members}) == 1,
            "verification": check,
            "articles": [member_view(m) for m in members[:8]],
        })

    if dropped:
        singles = sorted(singles + dropped, key=lambda a: score_cluster([a], now), reverse=True)
    radar = [member_view(a) | {"urgency": a.get("urgency"), "topic": a.get("topic")} for a in singles[: config.RADAR_ITEMS]]

    feeds = load_feeds()
    state = load_json(config.DATA / "feed_state.json", {})
    health = feed_health(feeds, state, now)
    digest = {
        "generated_at": iso(now), "window_hours": config.DIGEST_HOURS,
        "stats": {
            "articles_stored": len(allarts), "articles_considered": len(arts),
            "outlets": len({a["outlet"] for a in arts}), "clusters_total": len(clusters),
            "single_source_items": len(singles), "regroup": regroup, "full_text": ft,
            "feeds_total": len(feeds), "feeds_ok": sum(1 for h in health if h["status"] == "ok"),
            "feeds_failing": sum(1 for h in health if h["status"] == "failing"),
        },
        "clusters": out_clusters, "radar": radar,
    }
    save_json(config.DATA / "digest.json", digest)
    save_json(config.DATA / "feed_health.json", health)
    write_markdown(config.DATA / "digest_top.md", digest)
    try:
        brief_files.write(digest, clusters[: config.MAX_CLUSTERS], singles)
    except Exception as e:  # never lose the main digest because of the split files
        print(f"brief files failed: {type(e).__name__}: {e}")
    (config.DATA / ".nojekyll").write_text("")
    print(f"digest written: {len(out_clusters)} stories, {len(radar)} radar items")
    return digest


if __name__ == "__main__":
    run()
