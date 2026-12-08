"""Second pass over the story groups that the embedding clusterer (HDBSCAN) produces.

HDBSCAN is run in "leaf" mode with groups as small as two articles, so it over-splits:
one real story ends up as several small clusters (each ranked low, with a thin outlet
count), related reports stay as lone "single source" items, and weakly related articles
sometimes share a cluster. This pass repairs that using the tags we already have
(headline, one-line summary, named entities), with no extra model calls:

1. eject    articles that have almost nothing in common with the rest of their cluster
2. merge    clusters (and loose articles) that are clearly the same story

Everything here is deterministic, so it can be tested offline against real stored articles.
"""
import re

import numpy as np
from scipy import sparse

STOP = set(
    "the a an and or of to in on at for by with from as is are was were be been it its this that these those "
    "has have had will would says said say after over into amid new more than their his her he she they who "
    "whom what which about up out not no but also us one two three first last year years day days week time "
    "report reports news live update updates".split()
)
_WORD = re.compile(r"[^\W_]+(?:'[^\W_]+)?", re.UNICODE)
_NONWORD = re.compile(r"[^\w ]", re.UNICODE)


def _entities(a):
    out = []
    for e in a.get("entities") or []:
        e = _NONWORD.sub("", str(e).lower()).strip()
        if len(e) >= 4:
            out.append(e)
    return out


def tokens(a):
    """Words from the headline and the tag-time summary, plus the named entities (counted double)."""
    text = f"{a.get('title', '')} {a.get('ai_summary') or a.get('summary') or ''}".lower()
    words = [w for w in _WORD.findall(text) if len(w) > 2 and w not in STOP]
    words = [w[:-1] if w.endswith("s") and len(w) > 4 else w for w in words]
    ents = []
    for e in _entities(a):
        ents.append("E_" + e.replace(" ", "_"))
        ents.extend("e_" + z for z in e.split() if len(z) > 2 and z not in STOP)
    return words + ents * 2


def _row_normalise(m):
    n = np.sqrt(m.multiply(m).sum(axis=1)).A1
    n[n == 0] = 1.0
    return sparse.diags(1.0 / n) @ m


def _tfidf(articles):
    from sklearn.feature_extraction.text import TfidfVectorizer

    vec = TfidfVectorizer(analyzer=lambda x: x, sublinear_tf=True, min_df=2)
    try:
        return vec.fit_transform([tokens(a) for a in articles])
    except ValueError:      # nothing repeated anywhere (tiny or empty input)
        return None


def _cos(a, b):
    na = np.sqrt(a.multiply(a).sum())
    nb = np.sqrt(b.multiply(b).sum())
    if na == 0 or nb == 0:
        return 0.0
    return float(a.multiply(b).sum() / (na * nb))


def eject_outliers(X, labels, below):
    """Cut articles that share almost nothing with the rest of their cluster.

    An article goes if its best match inside the cluster is under `below`. A pair that
    does not match each other is dissolved. Returns (new labels, number ejected)."""
    labels = np.array(labels, dtype=int).copy()
    ejected = 0
    for lab in sorted(set(labels.tolist()) - {-1}):
        rows = np.where(labels == lab)[0]
        if len(rows) < 2:
            continue
        sim = (X[rows] @ X[rows].T).toarray()
        np.fill_diagonal(sim, 0.0)
        best = sim.max(axis=1)
        for r, b in zip(rows, best):
            if b < below:
                labels[r] = -1
                ejected += 1
    # a cluster left with a single article is just a single
    for lab in sorted(set(labels.tolist()) - {-1}):
        rows = np.where(labels == lab)[0]
        if len(rows) == 1:
            labels[rows[0]] = -1
    return labels, ejected


def merge_same_story(articles, X, labels, hard, soft, max_size, rare_df):
    """Join groups that are the same story. Loose articles are treated as groups of one.

    Two groups join when their combined TF-IDF centroids have cosine >= `hard`, or >= `soft`
    while they share a rare named entity (one that appears in at most `rare_df` of the
    starting groups, so "Trump" or "Iran" never count). Greedy, best pair first, groups
    never grow past `max_size`. Returns (new labels, number of joins)."""
    labels = np.array(labels, dtype=int)
    n_art = len(articles)
    unit_of = np.empty(n_art, dtype=int)
    units = []
    for lab in sorted(set(labels.tolist()) - {-1}):
        rows = np.where(labels == lab)[0].tolist()
        for r in rows:
            unit_of[r] = len(units)
        units.append(rows)
    for r in np.where(labels == -1)[0].tolist():
        unit_of[r] = len(units)
        units.append([r])
    n = len(units)

    member = sparse.csr_matrix(
        (np.ones(n_art), (unit_of, np.arange(n_art))), shape=(n, n_art))
    U = _row_normalise(member @ X)

    ents = [set(e for r in rows for e in _entities(articles[r])) for rows in units]
    df = {}
    for s in ents:
        for e in s:
            df[e] = df.get(e, 0) + 1
    rare = {e for e, c in df.items() if c <= rare_df}

    P = (U @ U.T).tocoo()
    keep = (P.data >= soft) & (P.row < P.col)
    pairs = sorted(zip(P.data[keep].tolist(), P.row[keep].tolist(), P.col[keep].tolist()), reverse=True)

    parent = list(range(n))
    size = [len(r) for r in units]
    vec = {i: U.getrow(i) for i in range(n)}
    gents = [set(s & rare) for s in ents]

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    joins = 0
    for _, i, j in pairs:
        a, b = find(i), find(j)
        if a == b or size[a] + size[b] > max_size:
            continue
        c = _cos(vec[a], vec[b])
        if c < soft:
            continue
        if c < hard and not (gents[a] & gents[b]):
            continue
        parent[b] = a
        size[a] += size[b]
        vec[a] = vec[a] + vec[b]
        gents[a] |= gents[b]
        del vec[b]
        joins += 1

    groups = {}
    for r in range(n_art):
        groups.setdefault(find(unit_of[r]), []).append(r)
    out = -np.ones(n_art, dtype=int)
    next_label = 0
    for rows in groups.values():
        if len(rows) >= 2:
            out[rows] = next_label
            next_label += 1
    return out, joins


def refine(articles, labels, hard=0.55, soft=0.45, max_size=40, eject_below=0.10, rare_df=8):
    """Repair the clusterer's grouping. Returns (labels, report). Never raises on odd input."""
    labels = np.array(labels, dtype=int)
    report = {"ejected": 0, "joined": 0, "clusters_before": len(set(labels.tolist()) - {-1})}
    if len(articles) < 4:
        report["clusters_after"] = report["clusters_before"]
        return labels, report
    X = _tfidf(articles)
    if X is None:
        report["clusters_after"] = report["clusters_before"]
        return labels, report
    labels, report["ejected"] = eject_outliers(X, labels, eject_below)
    labels, report["joined"] = merge_same_story(articles, X, labels, hard, soft, max_size, rare_df)
    report["clusters_after"] = len(set(labels.tolist()) - {-1})
    return labels, report


def weakest_member(members):
    """Index of the article that fits the rest of a cluster worst (used when Gemini calls it incoherent)."""
    if len(members) < 3:
        return None
    X = _tfidf(members)
    if X is None:
        return None
    sim = (X @ X.T).toarray()
    np.fill_diagonal(sim, 0.0)
    return int(sim.mean(axis=1).argmin())
