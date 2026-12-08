"""Cheap, deterministic checks on a Gemini cluster summary against the text it was given.

Gemini only ever sees the article text we send it, so any number or name in its summary that is
not in that text was invented (or garbled). This flags those for review. It cannot prove a fact
is true, only that the summary is not saying more than its sources did."""
import re

NUM = re.compile(r"\d[\d,]*(?:\.\d+)?")
NAME = re.compile(r"\b[A-Z][A-Za-zÀ-ɏ'’-]{2,}\b")
# Capitalised words that are not names (sentence openers, months, days, generic nouns).
COMMON = set(
    "The This That These Those There Their They Its His Her She And But For With From After Before During While "
    "When Where Who What Which Why How Also However Although Despite Following According Officials Reports "
    "Monday Tuesday Wednesday Thursday Friday Saturday Sunday January February March April May June July "
    "August September October November December President Prime Minister Minister Secretary General Senator "
    "Former Chief Director Leader Government Ministry Court Police Army Military Forces Several Some Many "
    "Most One Two Three Four Five Six Seven Eight Nine Ten Both Each Another Other Over Under Between "
    "Among Across Within Without Since Until Because Reuters Not Now Local National International".split()
)


def _digits(s):
    return s.replace(",", "")


def _numbers(text):
    out = set()
    for n in NUM.findall(text):
        n = _digits(n).rstrip(".")
        try:
            v = float(n)
        except ValueError:
            continue
        if v < 10 or (2020 <= v <= 2030 and "." not in n):
            continue          # small counts and years are often rephrased or inferred
        out.add(n)
    return out


def _names(text):
    out = []
    for sent in re.split(r"(?<=[.!?])\s+", text):
        words = NAME.findall(sent)
        first = sent.lstrip()[:1]
        for i, w in enumerate(words):
            if w in COMMON:
                continue
            if i == 0 and sent.lstrip().startswith(w) and first.isupper() and w.lower() in {"the", "a", "an"}:
                continue
            if w not in out:
                out.append(w)
    return out


def check(info, items):
    """info: the summary dict from Gemini. items: [{"n", "outlet", "text"}] exactly as sent to it.
    Returns the verification record stored on the cluster."""
    blob = " ".join(it["text"] for it in items).lower()
    blob_digits = _digits(blob)
    claim_text = " ".join([info.get("summary", "")] + list(info.get("key_facts") or []))

    bad_numbers = sorted(n for n in _numbers(claim_text) if n not in blob_digits)
    bad_names = [w for w in _names(claim_text) if w.lower() not in blob][:8]

    facts = list(info.get("key_facts") or [])
    raw = info.get("fact_sources") or []
    fact_outlets, single = [], []
    for i, _ in enumerate(facts):
        nums = raw[i] if i < len(raw) and isinstance(raw[i], list) else []
        outlets = []
        for k in nums:
            if isinstance(k, int) and 1 <= k <= len(items) and items[k - 1]["outlet"] not in outlets:
                outlets.append(items[k - 1]["outlet"])
        fact_outlets.append(outlets)
        if len(outlets) == 1:
            single.append(i)
        # a fact must be in the items it cites
        if outlets:
            cited = " ".join(items[k - 1]["text"] for k in nums if isinstance(k, int) and 1 <= k <= len(items))
            cited_digits = _digits(cited.lower())
            for n in _numbers(facts[i]):
                if n not in cited_digits and n not in bad_numbers:
                    bad_numbers.append(n)

    return {
        "unsupported_numbers": bad_numbers,
        "unsupported_names": bad_names,
        "key_fact_sources": fact_outlets,
        "single_source_facts": single,
        "needs_review": bool(bad_numbers) or len(bad_names) >= 3,
    }
