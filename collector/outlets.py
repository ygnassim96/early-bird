"""Which outlets count as local for a country monitor (US, UK, Egypt), and how much.

The US, UK and Egypt monitors should lean on the outlets that cover that country from the ground, plus the
regional outlets that follow it closely, and only lightly on international outlets that mention it among many
other things. An outlet gets a weight per monitor:

  HOME       1.0   based in that country (by name or web domain)
  REGIONAL   0.8   covers that country as part of its core beat (Arab-region outlets for Egypt)
  GENERAL    0.3   international outlet or wire with no special tie to the country
  FOREIGN    0.1   outlet with a narrow home focus elsewhere (an Israeli, Iranian or Russian outlet for the UK)

These are classifications of outlet names we already receive, not feeds, so nothing here fetches anything.
An outlet we have not classified is GENERAL, which is the safe default: it can support a story but cannot
make it a monitor story on its own.
"""
from urllib.parse import urlparse

HOME_W, REGIONAL_W, GENERAL_W, FOREIGN_W = 1.0, 0.8, 0.3, 0.1
# International and foreign-focused outlets can support a story but not carry it: together they add at most this much
OUTSIDE_CAP = 1.0

HOME = {
    "egypt": {
        "ahram online", "al-ahram", "al-masry al-youm", "al-destour", "egypt independent", "egypt today",
        "egyptian gazette", "egyptian streets", "daily news egypt", "dailynewsegypt", "mada masr", "manassa",
        "cairoscene", "business today egypt", "egypt oil & gas", "egypt state information service",
        "egypt (via google news)", "ahram online (via google news)",
        "الهيئة العامة للاستعلامات",
        "مصر وأفريقيا", "mof.gov.eg",
    },
    "uk": {
        "bbc", "sky news", "the guardian", "the independent", "the telegraph", "daily mail", "daily express",
        "huffpost uk", "jewish news", "bank of england", "financial times", "the economist", "the sun",
        "the spectator", "politicshome", "the conversation uk",
    },
    "us": {
        "new york times", "the new york times", "washington post", "the washington post", "cnn", "cbs news",
        "nbc news", "abc news", "npr", "wall street journal", "axios", "fox news", "national review", "politico",
        "roll call", "semafor", "the atlantic", "the hill", "cnbc", "marketwatch", "barron's", "yahoo finance",
        "the daily beast", "forbes", "federal reserve", "thestreet", "bloomberg", "the conversation",
        "ap news", "pbs newshour", "usa today", "los angeles times", "chicago tribune", "newsweek",
    },
}
# Domains that mark an outlet as home even when we have not named it
HOME_DOMAIN_SUFFIX = {
    "egypt": (".eg", ".com.eg", ".org.eg", ".gov.eg"),
    "uk": (".uk", ".co.uk", ".org.uk", ".gov.uk"),
    "us": (".gov", ".mil"),
}
# Outlets whose core beat includes the country, though they are based elsewhere
REGIONAL = {
    "egypt": {
        "al jazeera", "al jazeera english", "al-monitor", "arab news", "arab news (via google news)",
        "the new arab", "the new arab (via google news)", "the national", "the national (uae)",
        "middle east eye", "gulf news", "the arab weekly", "global arab network", "tradearabia",
        "sudan tribune", "anadolu ajansi", "anadolu agency",
    },
    "uk": set(),
    "us": set(),
}
# Outlets with a narrow home focus elsewhere: a weak signal for these monitors
FOREIGN = {
    "haaretz", "jerusalem post", "the jerusalem post", "jerusalem post (via google news)", "times of israel",
    "the times of israel", "israel national news", "tehran times", "iran international", "tass", "xinhua",
    "global times", "meduza", "the moscow times", "yonhap", "times of india", "the times of india",
    "scroll", "the hindu", "dawn", "global times", "nk news",
}


def _norm(name) -> str:
    return (name or "").strip().lower()


def _domain(url) -> str:
    try:
        return urlparse(url or "").netloc.lower().split(":")[0]
    except ValueError:
        return ""


def weight(outlet, url, key) -> float:
    """Weight of one outlet for the `key` monitor ('us', 'uk' or 'egypt')."""
    n = _norm(outlet)
    if n in HOME.get(key, ()):
        return HOME_W
    dom = _domain(url)
    if dom and any(dom.endswith(s) for s in HOME_DOMAIN_SUFFIX.get(key, ())):
        return HOME_W
    if n in REGIONAL.get(key, ()):
        return REGIONAL_W
    if n in FOREIGN:
        return FOREIGN_W
    return GENERAL_W


def _best_weights(members, key):
    best = {}
    for m in members:
        w = weight(m.get("outlet"), m.get("real_url") or m.get("url"), key)
        o = _norm(m.get("outlet"))
        if w > best.get(o, 0.0):
            best[o] = w
    return list(best.values())


def home_score(members, key) -> float:
    """Weight from home and regional outlets only (each distinct outlet once)."""
    return round(sum(w for w in _best_weights(members, key) if w >= REGIONAL_W), 2)


def local_score(members, key) -> float:
    """Home and regional outlets in full, plus international and foreign-focused outlets up to OUTSIDE_CAP."""
    ws = _best_weights(members, key)
    inside = sum(w for w in ws if w >= REGIONAL_W)
    outside = sum(w for w in ws if w < REGIONAL_W)
    return round(inside + min(OUTSIDE_CAP, outside), 2)
