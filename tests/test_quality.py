"""Tests for the digest accuracy work: regrouping, summary checks, full-text fetch, junk titles, edition plan.
All offline: no Gemini calls and no network."""
import numpy as np
import pytest

from collector import config, digest, fulltext, grouping, verify, brief_files


def art(i, outlet, title, summary="", entities=(), **kw):
    return {"id": str(i), "outlet": outlet, "title": title, "ai_summary": summary, "entities": list(entities),
            "url": f"https://{outlet.lower().replace(' ', '')}.example/{i}", **kw}


# ---------- grouping ----------

def _story_a(start):
    return [
        art(start, "Reuters", "Israel army chief Eisenkot resigns over Gaza plan",
            "Gadi Eisenkot resigned as army chief over the Gaza plan", ["Gadi Eisenkot", "Israel"]),
        art(start + 1, "BBC", "Eisenkot quits as Israeli army chief",
            "Gadi Eisenkot quit as army chief amid Gaza plan dispute", ["Gadi Eisenkot", "Israel"]),
        art(start + 2, "AP", "Israeli army chief Eisenkot steps down",
            "Eisenkot steps down as army chief over Gaza plan", ["Gadi Eisenkot"]),
    ]


def _story_b(start):
    return [
        art(start, "FT", "Nvidia files annual report with SEC",
            "Nvidia filed its annual report showing data centre revenue", ["Nvidia", "SEC"]),
        art(start + 1, "CNBC", "Nvidia annual filing shows data centre growth",
            "Nvidia annual filing data centre revenue growth", ["Nvidia", "SEC"]),
    ]


def test_refine_merges_split_story():
    arts = _story_a(0) + _story_b(10) + [art(20, "Local", "Council approves new bike lanes", "bike lanes", ["Council"])]
    # HDBSCAN-style over-split: story A in two clusters, one loose article, story B whole
    labels = np.array([0, 0, 1, 2, 2, -1])
    new, report = grouping.refine(arts, labels)
    assert new[0] == new[1] == new[2], "the three Eisenkot reports belong together"
    assert new[3] == new[4], "Nvidia stays together"
    assert new[0] != new[3], "different stories stay apart"
    assert report["clusters_after"] <= report["clusters_before"]


def test_refine_ejects_stray_article():
    arts = _story_a(0) + [art(9, "Blog", "Best pasta recipes for winter", "pasta recipes", ["Pasta"])]
    labels = np.array([0, 0, 0, 0])
    new, report = grouping.refine(arts, labels)
    assert new[3] == -1 and new[0] == new[1] == new[2]
    assert report["ejected"] == 1


def test_refine_does_not_merge_unrelated():
    a = [art(0, "A", "Floods hit northern Italy", "floods Italy rivers", ["Italy"]),
         art(1, "B", "Italy floods displace thousands", "floods Italy displaced", ["Italy"]),
         art(2, "C", "Brazil central bank holds rates", "Brazil central bank rates", ["Brazil"]),
         art(3, "D", "Brazil keeps interest rate steady", "Brazil interest rate central bank", ["Brazil"])]
    new, _ = grouping.refine(a, np.array([0, 0, 1, 1]))
    assert new[0] == new[1] and new[2] == new[3] and new[0] != new[2]


def test_refine_small_input_is_unchanged():
    arts = _story_a(0)[:2]
    labels = np.array([0, 0])
    new, _ = grouping.refine(arts, labels)
    assert list(new) == [0, 0]


def test_refine_respects_max_size():
    arts = [art(i, f"O{i}", "Eisenkot resigns as army chief", "Eisenkot army chief resigns Gaza", ["Gadi Eisenkot"])
            for i in range(10)]
    labels = np.array([i // 2 for i in range(10)])
    new, _ = grouping.refine(arts, labels, max_size=4)
    assert max(np.bincount(new[new >= 0])) <= 4


def test_weakest_member():
    members = _story_a(0) + [art(9, "Blog", "Best pasta recipes", "pasta recipes", ["Pasta"])]
    assert grouping.weakest_member(members) == 3
    assert grouping.weakest_member(members[:2]) is None


# ---------- verify ----------

ITEMS = [
    {"n": 1, "outlet": "Reuters", "text": "The quake killed 26 people and injured 1,200 in Kabul, officials said. Rescuers searched the tunnel."},
    {"n": 2, "outlet": "BBC", "text": "At least 26 died in the Kabul tunnel fire, the health ministry said."},
]


def test_verify_accepts_supported_summary():
    info = {"summary": "A tunnel fire in Kabul killed 26 people.", "key_facts": ["26 people died", "1,200 injured"],
            "fact_sources": [[1, 2], [1]]}
    v = verify.check(info, ITEMS)
    assert v["unsupported_numbers"] == []
    assert not v["needs_review"]
    assert v["key_fact_sources"] == [["Reuters", "BBC"], ["Reuters"]]
    assert v["single_source_facts"] == [1]


def test_verify_flags_invented_number():
    info = {"summary": "The fire killed 62 people.", "key_facts": ["62 dead"], "fact_sources": [[1]]}
    v = verify.check(info, ITEMS)
    assert "62" in v["unsupported_numbers"]
    assert v["needs_review"]


def test_verify_flags_number_not_in_cited_item():
    info = {"summary": "Fire in Kabul.", "key_facts": ["1,200 injured"], "fact_sources": [[2]]}   # 1,200 only in item 1
    v = verify.check(info, ITEMS)
    assert "1200" in v["unsupported_numbers"]


def test_verify_flags_invented_names():
    info = {"summary": "Mayor Hassan Rahimi and Colonel Zadran blamed Qatar Airways.", "key_facts": []}
    v = verify.check(info, ITEMS)
    assert len(v["unsupported_names"]) >= 3 and v["needs_review"]


def test_verify_handles_missing_fields():
    v = verify.check({}, ITEMS)
    assert v["needs_review"] is False and v["key_fact_sources"] == []


# ---------- junk titles ----------

@pytest.mark.parametrize("t", ["Italy", "Illinois", "247AJPY.JPx", "Latest News", "Daily news bulletin 7 December", "", None])
def test_junk_titles(t):
    assert digest.is_junk_title(t)


@pytest.mark.parametrize("t", ["Tunnel fire kills 26 in Kabul", "Fed holds rates steady", "UK inflation falls to 3.2%"])
def test_real_titles_pass(t):
    assert not digest.is_junk_title(t)


# ---------- summary input and full text ----------

def test_item_text_prefers_full_text():
    m = {"title": "t", "outlet": "o", "text": "short", "full_text": "long " * 50, "ai_summary": "tag"}
    assert digest._item_text(m).startswith("long")
    assert digest._item_text({"title": "t", "outlet": "o", "ai_summary": "tag"}) == "tag"


def test_summary_items_respect_total_budget(monkeypatch):
    monkeypatch.setattr(config, "SUMMARY_TOTAL_CHARS", 300)
    monkeypatch.setattr(config, "SUMMARY_ITEM_CHARS", 200)
    members = [{"title": f"t{i}", "outlet": f"o{i}", "full_text": "x" * 1000} for i in range(8)]
    items = digest.summary_items(members)
    assert sum(len(i["text"]) for i in items) <= 300
    assert [i["n"] for i in items] == list(range(1, len(items) + 1))


def test_fulltext_skips_paywalled_and_google(monkeypatch):
    monkeypatch.setattr(config, "PAYWALLED_DOMAINS", {"paywall.example"}, raising=False)
    ms = [{"outlet": "A", "url": "https://paywall.example/a", "text": ""},
          {"outlet": "B", "url": "https://news.google.com/rss/articles/xyz", "text": ""},
          {"outlet": "C", "url": "https://free.example/c", "text": "abc"}]
    assert [m["outlet"] for m in fulltext.pick(ms, 5)] == ["C"]


def test_fulltext_fetch_all_adds_text_and_survives_errors():
    ms = [[{"outlet": "A", "url": "https://a.example/1", "text": "ab"}, {"outlet": "B", "url": "https://b.example/1", "text": ""}]]

    def fetcher(url, chars):
        if "b.example" in url:
            raise RuntimeError("boom")
        return "full article text " * 10

    stats = fulltext.fetch_all(ms, per_cluster=4, budget_s=30, workers=2, fetcher=fetcher)
    assert stats["gained"] == 1 and "full_text" in ms[0][0] and "full_text" not in ms[0][1]


def test_fulltext_off_by_setting():
    assert fulltext.fetch_all([[{"outlet": "A", "url": "https://a.example", "text": ""}]], per_cluster=0)["tried"] == 0


def test_fetch_text_limit_param():
    from collector import enrich
    import inspect
    assert "limit" in inspect.signature(enrich.fetch_text).parameters


# ---------- config ----------

def test_other_topic_no_longer_excluded():
    assert "other" not in config.EXCLUDE_TOPICS
    assert {"sports", "culture"} <= config.EXCLUDE_TOPICS


# ---------- edition plan ----------

def _cl(rank, headline, outlets, topic="politics", region="US"):
    return {"rank": rank, "headline": headline, "n_outlets": outlets, "n_articles": outlets,
            "outlets": [f"O{i}" for i in range(outlets)], "topic": topic, "region": region, "key_facts": ["a"],
            "summary": "s", "coherent": True, "verification": None}


def test_plan_function_exists_and_never_pads():
    assert hasattr(brief_files, "edition_plan")
    plan = brief_files.edition_plan([], [], "2026-12-07T00:00:00Z")
    assert all(v == [] for v in plan["sections"].values())
    assert set(plan["sections"]) >= {"top", "us", "uk", "egypt", "economy", "politics"}
