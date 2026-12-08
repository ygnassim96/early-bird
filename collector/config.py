"""Shared settings. Everything can be overridden with environment variables."""
import os
import pathlib

ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA = pathlib.Path(os.environ.get("DATA_DIR", ROOT / "data"))
FEEDS_CSV = pathlib.Path(os.environ.get("FEEDS_CSV", ROOT / "feeds.csv"))

# Articles older than this are dropped (Meridian keeps 48 hours).
RETAIN_HOURS = int(os.environ.get("RETAIN_HOURS", "48"))
# The digest looks at this many hours of articles.
DIGEST_HOURS = int(os.environ.get("DIGEST_HOURS", "30"))

UA_TOKEN = "EarlyBird"
UA = f"Mozilla/5.0 (compatible; {UA_TOKEN}/1.0)"

# How often each feed tier is checked, in minutes.
TIER_MINUTES = {1: 60, 2: 240, 3: 360, 4: 1440}

# A feed whose newest item is older than this many hours is "stale", by tier.
# Tier 4 feeds are weekly or slower by design.
FETCH_WORKERS = int(os.environ.get("FETCH_WORKERS", "16"))
STALE_HOURS = {1: 12, 2: 36, 3: 96, 4: 240}
# How many fetch problems in a row before a feed counts as broken or blocked.
BROKEN_AFTER = 3

# Outlets that hide article text behind a paywall: use the RSS summary only.
PAYWALLED_DOMAINS = {
    "wsj.com", "ft.com", "barrons.com", "haaretz.com", "economist.com",
    "bloomberg.com", "washingtonpost.com", "nytimes.com", "scmp.com",
    "asia.nikkei.com", "nikkei.com", "foreignaffairs.com",
}

# Topics left out of the digest (the brief is about world affairs). "other" is NOT excluded: the tagger
# used it for real news such as accidents and disasters (a 26-death tunnel fire was lost this way);
# titles that are only a section name or ticker code are dropped by digest.is_junk_title instead.
EXCLUDE_TOPICS = set(
    t.strip() for t in os.environ.get("EXCLUDE_TOPICS", "sports,culture").split(",") if t.strip()
)

MAX_ENRICH_PER_RUN = int(os.environ.get("MAX_ENRICH_PER_RUN", "500"))
# Decoding is just an HTTP request per link, with no Gemini cost, so this can run
# well ahead of the tag cap above: raised from 150 to clear the Google News backlog
# left by the decoder bug (fixed 2026-11-07) within a few runs instead of a day.
MAX_GNEWS_DECODE_PER_RUN = int(os.environ.get("MAX_GNEWS_DECODE_PER_RUN", "800"))
TAG_BATCH = int(os.environ.get("TAG_BATCH", "12"))
TEXT_CHARS = int(os.environ.get("TEXT_CHARS", "1000"))

MAX_CLUSTERS = int(os.environ.get("MAX_CLUSTERS", "120"))
SUMMARISE_TOP = int(os.environ.get("SUMMARISE_TOP", "60"))
RADAR_ITEMS = int(os.environ.get("RADAR_ITEMS", "60"))

# Second pass over the clusters (collector/grouping.py). REGROUP=0 turns it off.
REGROUP = os.environ.get("REGROUP", "1") != "0"
GROUP_MERGE_HARD = float(os.environ.get("GROUP_MERGE_HARD", "0.55"))   # centroid cosine that always joins
GROUP_MERGE_SOFT = float(os.environ.get("GROUP_MERGE_SOFT", "0.45"))   # joins only if a rare entity is shared
GROUP_MAX_SIZE = int(os.environ.get("GROUP_MAX_SIZE", "40"))
GROUP_EJECT_BELOW = float(os.environ.get("GROUP_EJECT_BELOW", "0.10"))
GROUP_RARE_DF = int(os.environ.get("GROUP_RARE_DF", "8"))

# Full article text for the summaries (collector/fulltext.py). The stored text is cut at TEXT_CHARS, so the
# digest fetches more for the articles it is about to summarise. FULLTEXT_PER_CLUSTER=0 turns it off.
FULLTEXT_PER_CLUSTER = int(os.environ.get("FULLTEXT_PER_CLUSTER", "4"))
FULLTEXT_CHARS = int(os.environ.get("FULLTEXT_CHARS", "6000"))
FULLTEXT_BUDGET_S = int(os.environ.get("FULLTEXT_BUDGET_S", "300"))
FULLTEXT_WORKERS = int(os.environ.get("FULLTEXT_WORKERS", "6"))
SUMMARY_ITEM_CHARS = int(os.environ.get("SUMMARY_ITEM_CHARS", "2500"))     # per article sent to Gemini
SUMMARY_TOTAL_CHARS = int(os.environ.get("SUMMARY_TOTAL_CHARS", "16000"))  # per cluster sent to Gemini

# Country monitors (US/UK/Egypt): a story needs at least this much local weight (see collector/outlets.py), e.g.
# one home outlet, or two regional outlets, or one regional plus several international ones.
MONITOR_MIN_LOCAL = float(os.environ.get("MONITOR_MIN_LOCAL", "1.0"))
# How much the overall story rank adds to a monitor ranking, next to the local weight (0 = local weight only; keep it small so it only breaks ties)
MONITOR_RANK_BLEND = float(os.environ.get("MONITOR_RANK_BLEND", "0.05"))
