"""Country monitors lean on local and regional outlets (collector/outlets.py, brief_files.monitor_pick)."""
from collector import brief_files, outlets


def m(outlet, geo="egypt", url=None, title="Story"):
    return {"outlet": outlet, "geography": geo, "title": title, "entities": [], "url": url or f"https://{outlet.replace(' ', '').lower()}.example/x"}


def test_weights():
    assert outlets.weight("Ahram Online", "https://x/y", "egypt") == outlets.HOME_W
    assert outlets.weight("Al Jazeera English", "https://x/y", "egypt") == outlets.REGIONAL_W
    assert outlets.weight("Reuters", "https://x/y", "egypt") == outlets.GENERAL_W
    assert outlets.weight("Haaretz", "https://x/y", "uk") == outlets.FOREIGN_W
    assert outlets.weight("BBC", "https://x/y", "uk") == outlets.HOME_W
    assert outlets.weight("BBC", "https://x/y", "egypt") == outlets.GENERAL_W


def test_domain_marks_home():
    assert outlets.weight("Some Paper", "https://www.somepaper.co.uk/a", "uk") == outlets.HOME_W
    assert outlets.weight("Some Paper", "https://news.somepaper.com.eg/a", "egypt") == outlets.HOME_W
    assert outlets.weight("Some Paper", "https://somepaper.com/a", "uk") == outlets.GENERAL_W


def test_international_outlets_are_capped():
    many = [m(f"Intl {i}") for i in range(20)]
    assert outlets.local_score(many, "egypt") == outlets.OUTSIDE_CAP
    assert outlets.home_score(many, "egypt") == 0.0


def test_each_outlet_counts_once():
    assert outlets.local_score([m("Ahram Online"), m("Ahram Online")], "egypt") == 1.0


def _pair(rank, members, score=5.0):
    c = {"rank": rank, "score": score, "headline": f"h{rank}", "n_outlets": len({x["outlet"] for x in members})}
    return c, {"members": members}


def test_foreign_press_alone_does_not_make_a_uk_story():
    members = [m("Haaretz", "uk"), m("Jerusalem Post", "uk"), m("Times of Israel", "uk"), m("Reuters", "uk")]
    assert brief_files.monitor_pick([_pair(1, members)], "uk") == []


def test_local_coverage_beats_wide_international_coverage():
    wide = _pair(1, [m(f"Intl {i}", "egypt") for i in range(25)] + [m("Ahram Online", "egypt")], score=14.0)
    local = _pair(2, [m("Ahram Online", "egypt"), m("Egypt Today", "egypt"), m("Al Jazeera", "egypt")], score=6.0)
    got = [c["rank"] for _, _, c, _ in brief_files.monitor_pick([wide, local], "egypt")]
    assert got == [2, 1]


def test_story_not_about_the_country_is_excluded():
    other = _pair(1, [m("Ahram Online", "france"), m("Egypt Today", "france")])
    assert brief_files.monitor_pick([other], "egypt") == []


def test_single_item_needs_a_home_or_regional_outlet():
    assert brief_files.monitor_single(m("Egypt Today"), "egypt")
    assert brief_files.monitor_single(m("Al Jazeera"), "egypt")
    assert not brief_files.monitor_single(m("Reuters"), "egypt")


def test_plan_fills_monitors_first_and_each_story_once():
    egy = _pair(7, [m("Ahram Online", "egypt"), m("Egypt Today", "egypt")])
    egy[0].update(outlets=["Ahram Online", "Egypt Today"], key_facts=[], coherent=True)
    plan = brief_files.edition_plan([egy], [], "t")
    assert [e["rank"] for e in plan["sections"]["egypt"]] == [7]
    assert all(e.get("rank") != 7 for k, v in plan["sections"].items() if k != "egypt" for e in v)
    assert plan["sections"]["egypt"][0]["local_score"] >= 2.0
