"""Local BM25 with positive IDF and an explicit lexical-evidence gate.

RRF combines rank, not relevance.  A one-word incidental overlap should
not become a full-confidence result merely because it ranks first.
"""
from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter, defaultdict
from typing import Dict, List

_ASCII_TOKEN = re.compile(r"[a-z0-9]+")
_CJK_CHAR = re.compile(r"[\u3400-\u9fff\uf900-\ufaff\U00020000-\U0002fa1f\u3040-\u30ff]")
STOPWORDS = frozenset("""
a an the this that these those is are was were be been being
i you he she it we they me him her us them my your his its our their
what which who whom whose when where why how
do does did doing done
have has had having
will would shall should can could may might must
not no nor
in on at by for with about against between into through during
before after above below to from up down out off over under
again further then once here there all any both each few more most
other some such only own same so than too very just
and or but if of as s t d ll re ve m
""".split())

MAX_QUERY_CHARS = 4096
MAX_QUERY_TERMS = 64


def tokenize(text: str) -> List[str]:
    # Unicode regex word boundaries exclude combining marks (e.g. Hindi
    # माँ and मैं collapsed to the same म). Preserve marks attached to
    # an alphanumeric base, and normalize canonically equivalent spellings.
    normalized = unicodedata.normalize("NFKC", unicodedata.normalize("NFKC", text).casefold())
    if normalized.isascii():
        return [term for term in _ASCII_TOKEN.findall(normalized) if term not in STOPWORDS]
    tokens = []
    clusters = []
    cjk = False

    def flush():
        if not clusters:
            return
        if cjk:
            # Segment unspaced CJK runs into overlapping bigrams of
            # base+mark clusters, not individual code points.
            tokens.extend(clusters if len(clusters) == 1 else
                          [clusters[i] + clusters[i + 1] for i in range(len(clusters) - 1)])
        else:
            term = "".join(clusters)
            if term not in STOPWORDS:
                tokens.append(term)
        clusters.clear()

    for char in normalized:
        if unicodedata.category(char).startswith("M"):
            if clusters:
                clusters[-1] += char
            continue
        if not char.isalnum():
            flush()
            continue
        next_cjk = bool(_CJK_CHAR.fullmatch(char))
        if clusters and next_cjk != cjk:
            flush()
        cjk = next_cjk
        clusters.append(char)
    flush()
    return tokens


def query_terms(query: str) -> List[str]:
    if not isinstance(query, str) or len(query) > MAX_QUERY_CHARS:
        return []
    # Fail closed rather than letting a long query turn into a partial,
    # misleading retrieval.  Repeated tokens don't amplify evidence.
    terms = list(dict.fromkeys(tokenize(query)))
    return terms if len(terms) <= MAX_QUERY_TERMS else []


def idf(n: int, df: int) -> float:
    """Positive Robertson-style IDF, including for one- and two-note corpora."""
    return math.log1p((n - df + 0.5) / (df + 0.5))


def ranked_postings(terms, postings, lengths, document_count, total_length,
                    topn=15, strict=False):
    """Rank matching postings with BM25; optionally require lexical coverage.

    Relevance admission is a separate heuristic, not a probability:
    multi-term queries need at least two distinct matched terms, at least
    40% of distinct terms, and 30% of their informative (capped-IDF) weight. Unknown terms count toward the
    denominator rather than disappearing. Dense retrieval can separately
    admit a semantic match when its configured distance gate passes.
    """
    if not terms or not document_count or topn <= 0:
        return []
    term_weights = {term: min(3.0, idf(document_count,
                                    len(postings.get(term, {})))) for term in terms}
    total_weight = sum(term_weights.values())
    avg_length = max(total_length / document_count, 1.0)
    scores = defaultdict(float)
    coverage = defaultdict(float)
    match_count = defaultdict(int)
    k1, b = 1.5, 0.75
    for term in terms:
        hits = postings.get(term, {})
        term_idf = idf(document_count, len(hits))
        for key, count in hits.items():
            length = lengths[key]
            normalizer = k1 * (1 - b + b * length / avg_length)
            scores[key] += term_idf * count * (k1 + 1) / (count + normalizer)
            coverage[key] += term_weights[term]
            match_count[key] += 1
    keys = sorted(scores, key=lambda key: (-scores[key], key))
    if strict and len(terms) > 1:
        keys = [key for key in keys if match_count[key] >= 2
                and match_count[key] >= 0.40 * len(terms)
                and coverage[key] >= 0.30 * total_weight]
    return keys[:topn]


class _MemoryIndex:
    def __init__(self, docs: List[Dict]):
        self.postings = defaultdict(dict)
        self.lengths = {}
        for doc in docs:
            if doc.get("superseded_by"):
                continue
            counts = Counter(tokenize(doc["tokens_text"]))
            if not counts:
                continue
            self.lengths[doc["key"]] = sum(counts.values())
            for term, count in counts.items():
                self.postings[term][doc["key"]] = count

    def rank(self, query: str, topn: int, strict: bool) -> List[str]:
        return ranked_postings(query_terms(query), self.postings, self.lengths,
                               len(self.lengths), sum(self.lengths.values()),
                               topn, strict)


def build_index(docs: List[Dict]):
    """Return the local lexical index and its exact path keys."""
    if not docs:
        return None, []
    docs = sorted(docs, key=lambda doc: doc["key"])
    return _MemoryIndex(docs), [d["key"] for d in docs]


def rank(query: str, bm25, keys: List[str], topn: int = 15,
         *, strict: bool = False) -> List[str]:
    if bm25 is None or not keys:
        return []
    return bm25.rank(query, max(0, min(100, topn)), strict)
