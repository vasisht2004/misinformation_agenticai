"""Group the archived claims into rumour families.

A rumour family is a recurring storyline: the same claim told again across
outlets and years, not a verdict class and not a single article. The
language model only writes a short name for the largest families. Which
claims share a family is decided by density clustering on a reduced
layout of the existing BGE-M3 vectors.

What this script refuses to do:

- It never loads the article body. The column list below is the whole read.
- It never builds an N×N similarity matrix. 52,099² float32 values are
  about 11 GB, and nothing here needs every pair. The only cosines are
  each clustered claim against its own family centroid.
- It never calls Tavily. The only model calls are llm.call_structured,
  at most one per family, and only for the 100 largest.

Usage:
    python scripts/build_families.py
    python scripts/build_families.py --tightness
"""

from __future__ import annotations

import json
import os
import re
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from pydantic import BaseModel, model_validator
from scipy import sparse
from sklearn.feature_extraction.text import CountVectorizer

import misinfo_agent.config as config

# The only columns this script is allowed to read. `content` is absent on
# purpose: the body is the article, it is large, and a family is a property
# of the claim that was embedded, not of the fact-checker's write-up.
# `form` is on the list because the task names it. It is not aggregated.
# The same story is an image one year and a video the next, so form
# describes the medium, not the storyline.
COLUMNS = (
    "article_id",
    "site",
    "date",
    "year",
    "primary_claim",
    "domain",
    "manipulation_type",
    "form",
)

# Same function words as misinfo_agent.memory. Copied, not imported:
# importing the search module pulls the BM25 stack into a script that
# only needs a word list. Content words ("india", "video", "viral") stay
# in. The class-based IDF already down-weights a word that is in every
# family, and a stoplist that removed them would hide a real story.
STOPWORDS = frozenset(
    {
        "a", "an", "the", "of", "to", "and", "or", "in", "on", "for", "from",
        "with", "by", "at", "as", "is", "are", "was", "were", "be", "been",
        "being", "this", "that", "it", "its", "will", "has", "have", "had",
        "but", "if", "into", "over", "than", "then", "so", "such", "their",
        "there", "these", "those", "he", "she", "they", "we", "you", "your",
        "his", "her", "our", "who", "what", "which", "when", "where", "do",
        "does", "did", "not", "no", "nor",
    }
)

# Whole words, lower case. "falsehood" is not "false", and "untrue" is
# not "true": the ban is the verdict vocabulary, not a substring search.
# The prompt lists the same five words. A name that uses one fails
# validation, call_structured retries, and a last failure keeps the
# keyword name instead of storing a verdict as a title.
VERDICT_WORDS = frozenset({"false", "fake", "hoax", "misleading", "true"})

# The task's caps. "More than 60%" and "over 10%" are strict: a run that
# lands on exactly 60% unclustered, or a family that is exactly 10% of
# the archive, does not trigger the second fit.
NOISE_CAP_PCT = 60.0
SHARE_CAP = 0.10

# First fit is the one the task asks for. The second fit is the one
# retry, with the smaller thresholds the task names, and only if the
# first fit misses a cap.
PRIMARY_MIN_CLUSTER_SIZE = 15
PRIMARY_MIN_SAMPLES = 5
RETRY_MIN_CLUSTER_SIZE = 10
RETRY_MIN_SAMPLES = 3

UMAP_LIMIT_S = 25 * 60
UMAP_COMPONENTS = 10
PCA_COMPONENTS = 64
NAME_LIMIT = 100
KEYWORD_K = 6
EXAMPLE_K = 8
RANDOM_FAMILIES = 20
RANDOM_SEED = 7
RANDOM_EXAMPLES = 5
# Bump when the reduction parameters below change, so a file from an
# older layout is not reused. A naming crash must not redo a 25-minute
# fit; a changed layout must not silently reuse the old one.
REDUCTION_VERSION = 1

PATTERNS = config.DATA_DIR / "patterns"
ASSIGNMENTS_PATH = PATTERNS / "claim_families.parquet"
SUMMARY_PATH = PATTERNS / "family_summary.csv"
CENTROIDS_PATH = PATTERNS / "family_centroids.npy"
CENTROID_IDS_PATH = PATTERNS / "family_centroids_ids.json"
META_PATH = PATTERNS / "family_meta.json"
TIGHTNESS_PATH = PATTERNS / "family_tightness.csv"
# The human audit in docs/rumour_families.md. "no" is a mixed family.
# "yes" is one storyline, including the three the auditor called borderline.
# The tightness cutoff is chosen on these 20 and then applied to all 910.
AUDITED_NO = (557, 723, 108, 787, 747)
AUDITED_YES = (
    270, 841, 610, 452, 202, 49, 425, 256, 744, 824, 4, 802, 517, 695, 119,
)
REDUCED_PATH = PATTERNS / "family_reduced.npy"
REDUCTION_PATH = PATTERNS / "family_reduction.json"
DOC_PATH = config.ROOT / "docs" / "rumour_families.md"
PROMPT_PATH = config.PROMPTS_DIR / "family_name_v1.txt"

# One global cutoff for the app. The 10th percentile means about 90% of
# archived members would still match their own centroid, and a single
# far member does not set the bar. Per-family cutoffs would be a second
# hidden parameter the app would have to store and explain.
MATCH_PERCENTILE = 10
MATCH_HOWTO = (
    "For every claim HDBSCAN assigned to a family, take the cosine "
    "between its original 1024-d vector and that family's unit-length "
    "centroid (the L2-normalised mean of the members' original vectors). "
    "member cosine = dot(member, centroid) / ||member||, because the "
    "centroid is stored unit-length and a drifted archive row is not "
    "treated as unit without checking. The threshold is NumPy's linear "
    "10th percentile of those cosines. Claims labelled -1 are excluded: "
    "they have no centroid. One number, not one per family, because the "
    "app needs a single match cutoff."
)

# Written into the report so a later reader can see which decisions were
# made up front, before the numbers came back. Run-specific fallbacks
# (PCA, quota, a rejected name) are appended when they happen.
CHOICES = (
    (
        "No article body, no pairwise matrix",
        "The read is limited to COLUMNS. The body is not a feature of the "
        "storyline, and it is large. Cosines are only member-to-own-centroid "
        "on the original vectors. A 52,099 by 52,099 matrix is not built.",
    ),
    (
        "UMAP, then PCA if it cannot finish",
        "The layout is 10 dimensions, cosine, 15 neighbours, min_dist 0, "
        "seed 42. min_dist 0 packs similar claims so a density cluster can "
        "see one story. n_jobs is 1 because a fixed seed is not stable "
        "across threads, and this UMAP forces a single job when a seed is "
        "set. umap-learn 0.6 warns that an unset compatibility_layout will "
        "switch to a new optimiser later, so the fit pins "
        "compatibility_layout=True, which is the legacy pipeline this "
        "version already ran. The fit runs in a child process. If that "
        "child is still alive after 25 minutes, or it errors, or "
        "umap-learn cannot be imported, the parent terminates it and fits "
        "a 64-d randomized PCA with seed 42. The child does not call Gemini.",
    ),
    (
        "One BLAS thread for the heavy fit",
        "Another agent is using this same checkout. The child inherits "
        "OMP, OpenBLAS, MKL, vecLib and Numba thread caps of 1, set in "
        "the parent before the process starts so they apply before the "
        "child imports NumPy. PCA and HDBSCAN in the parent run under "
        "threadpoolctl's limit of 1 for the same reason. The labels do "
        "not depend on using every core.",
    ),
    (
        "HDBSCAN uses Euclidean distance on the layout",
        "UMAP already turned cosine neighbourhoods into a Euclidean "
        "picture. Clustering that picture with cosine would measure a "
        "different distance from the one the layout was drawn with. The "
        "task says to cluster the reduced vectors and does not name "
        "another metric, so this is sklearn's Euclidean default. Excess "
        "of mass (eom) stays on: leaf mode would split one story into "
        "wording variants. copy=True is set explicitly because sklearn "
        "1.9 warns that the default flips from False to True in 1.10, "
        "and the reduced matrix is small.",
    ),
    (
        "A single cluster is allowed",
        "sklearn's default refuses to emit one cluster and labels every "
        "row -1. That would hide a collapsed layout from the 10% rule "
        "and would also fail the synthetic check (one tight family, one "
        "outlier). allow_single_cluster only matters when the condensed "
        "tree has a single cluster. It does not glue separate families "
        "together when more than one exists.",
    ),
    (
        "When the second fit runs, and which one is kept",
        "The first fit is min_cluster_size 15 and min_samples 5. The "
        "second fit (10 and 3) runs only if more than 60% of claims are "
        "-1 or one family holds more than 10% of claims. A run inside "
        "both caps beats a run outside them. Otherwise the lower score "
        "wins: unclustered fraction, plus how far the largest family's "
        "share sits over 10% (zero when it does not). A tie goes to more "
        "families, then to the 15/5 fit, which is the setting the task "
        "asked for.",
    ),
    (
        "Keywords are class-based TF-IDF",
        "score(word, family) = (count in the family / kept tokens in the "
        "family) * log(1 + A / count in the archive). A is the mean number "
        "of kept tokens per family. The archive count includes claims "
        "left at -1, so a word that is common in the unclustered mass is "
        "not distinctive either. This is c-TF-IDF: frequent here, rare in "
        "the rest. A word in only one claim is dropped (min_df 2); it "
        "cannot be a recurring story. Equal scores break alphabetically "
        "so the keyword name does not depend on hash order. Tokens are "
        "ASCII letters and digits of length at least 2, which matches an "
        "English archive and keeps a number such as 500.",
    ),
    (
        "Ties in the label mode, and what a year is",
        "Top domain and top manipulation type are the most common label. "
        "A tie uses alphabetical order so the winner does not depend on "
        "which row came first in the parquet. manipulation_type is the "
        "trick in the tables. Years come from the year column. A missing "
        "year is parsed from date, and only then. Both labels were made "
        "by Gemini with Prompt A and are not human-validated.",
    ),
    (
        "Examples are the centre, not the edge",
        "The claims shown for a family are the ones closest to its "
        "centroid, cosine on the original vectors, duplicate wording "
        "skipped. The name prompt gets up to 8. The random audit gets 5. "
        "A random member can be a claim HDBSCAN glued on at the fringe, "
        "which would not tell us whether the centre is one story. The "
        "centroid is the unit-length mean of the members' original "
        "vectors, not a centre in the 10-d layout: a new query is a "
        "1024-d embedding, and a 10-d point cannot be compared with it.",
    ),
    (
        "Who gets a model name",
        "The 100 largest families, smaller family id first on a size tie, "
        "each get one llm.call_structured call. The cache stays on, "
        "temperature is 0, purpose is family_name, prompt version is "
        "family_name_v1. A name longer than 6 words, or a name that uses "
        "a verdict word as a whole word, fails Pydantic and the gateway "
        "retries. If it still fails, the keyword name stays. A quota "
        "error stops the loop; later families keep keyword names. "
        "Families outside the top 100 are not sent. Keyword names are "
        "the top c-TF-IDF tokens joined, at most 6, lower case, because "
        "they are extracted words and not a sentence.",
    ),
    (
        "Comeback years and the random sample",
        "Comeback years means n_distinct_years: how many distinct "
        "calendar years the family was fact-checked in. The archive does "
        "not record a gap detector, and a story that returns in a later "
        "year is what that count measures. Ties break by larger size, "
        "then smaller family id. The 20 random families are a NumPy "
        "Generator seeded with 7, drawn without replacement from the "
        "sorted family ids, so the draw depends on the seed and the id "
        "set rather than on dict order.",
    ),
    (
        "What is saved, and when a layout is reused",
        "family ids are HDBSCAN's labels. -1 means no family. Centroid "
        "row i is family_centroids_ids.json[i], family ids ascending. "
        "claim_families.parquet stays in archive row order so it stays "
        "aligned with emb.npy. If family_reduced.npy and "
        "family_reduction.json match this version, the row count and the "
        "embedding file size, a later run reuses that layout. Delete "
        "those two files to fit again. Nothing under data/ is committed.",
    ),
)


class FamilyName(BaseModel):
    """The only field the naming call may return.

    call_structured turns a ValidationError into a retry. The retry is
    how a verdict word is rejected without this script parsing the model
    text a second time. After the gateway gives up, the caller keeps the
    keyword name.
    """

    name: str

    @model_validator(mode="after")
    def _plain_name(self):
        # A model that wraps the name in quotes, or pads it, has still
        # answered. Burning a retry on punctuation would spend quota on
        # a name we can clean. The word count is on the cleaned name.
        cleaned = " ".join(self.name.split())
        if len(cleaned) >= 2 and cleaned[0] == cleaned[-1] and cleaned[0] in "\"'":
            cleaned = " ".join(cleaned[1:-1].split())
        if not cleaned:
            raise ValueError("name is empty")
        words = cleaned.split(" ")
        if len(words) > 6:
            raise ValueError("name is longer than 6 words")
        # Whole tokens. "false," and "false-claim" both yield "false".
        # "falsehood" does not, and it is not one of the banned words.
        tokens = set(re.findall(r"[a-z0-9]+", cleaned.lower()))
        if tokens & VERDICT_WORDS:
            raise ValueError("name uses a verdict word")
        self.name = cleaned
        return self


def needs_retry(stats: dict) -> bool:
    """True when the task says to try the smaller thresholds once."""
    return stats["pct_unclustered"] > NOISE_CAP_PCT or stats["largest_share"] > SHARE_CAP


def within_caps(stats: dict) -> bool:
    return not needs_retry(stats)


def run_score(stats: dict) -> float:
    """Lower is better.

    Noise is the fraction of claims with no family. The second term is
    zero while the largest family is within 10%, and grows only by the
    overflow, so a slightly-too-big family is not punished like a blob
    that ate half the archive. Adding the two puts both failures the
    task named onto one scale.
    """
    noise = float(stats["pct_unclustered"]) / 100.0
    overflow = max(0.0, float(stats["largest_share"]) - SHARE_CAP)
    return noise + overflow


def keep_which(primary: dict, retry: dict) -> str:
    """'primary' or 'retry'.

    A run that satisfies both caps beats one that does not, even if the
    other has a lower score. That is the acceptance test the task gave.
    When both pass or both fail, the score breaks the tie, then the
    number of families, then the original 15/5 fit.
    """
    pin = within_caps(primary)
    rin = within_caps(retry)
    if pin and not rin:
        return "primary"
    if rin and not pin:
        return "retry"
    primary_score = run_score(primary)
    retry_score = run_score(retry)
    if retry_score < primary_score - 1e-12:
        return "retry"
    if primary_score < retry_score - 1e-12:
        return "primary"
    if int(retry["n_families"]) > int(primary["n_families"]):
        return "retry"
    return "primary"


def cluster_stats(labels: np.ndarray) -> dict:
    """Counts the task asks to print. Shares use every claim, not only
    the clustered ones: '10% of claims' includes the noise rows."""
    labels = np.asarray(labels)
    n = int(labels.shape[0])
    if n == 0:
        return {
            "n": 0,
            "n_families": 0,
            "n_unclustered": 0,
            "pct_unclustered": 0.0,
            "largest_family": 0,
            "largest_share": 0.0,
        }
    unclustered = int(np.sum(labels < 0))
    kept = labels[labels >= 0]
    if kept.size:
        counts = np.bincount(kept.astype(np.int64, copy=False))
        largest = int(counts.max())
        n_families = int(np.count_nonzero(counts))
    else:
        largest = 0
        n_families = 0
    return {
        "n": n,
        "n_families": n_families,
        "n_unclustered": unclustered,
        "pct_unclustered": 100.0 * unclustered / n,
        "largest_family": largest,
        "largest_share": largest / n,
    }


def cluster_reduced(reduced: np.ndarray, min_cluster_size: int, min_samples: int) -> np.ndarray:
    """HDBSCAN on the layout. Euclidean, one core, one cluster allowed.

    The reduced matrix is upcast once. HDBSCAN would copy it anyway, and
    an unaligned float32 buffer makes the neighbour search slower than
    the copy. n_jobs is 1 so this fit does not fan out across the machine.
    """
    from sklearn.cluster import HDBSCAN
    from threadpoolctl import threadpool_limits

    matrix = np.ascontiguousarray(reduced, dtype=np.float64)
    with threadpool_limits(limits=1):
        model = HDBSCAN(
            min_cluster_size=int(min_cluster_size),
            min_samples=int(min_samples),
            metric="euclidean",
            cluster_selection_method="eom",
            allow_single_cluster=True,
            copy=True,
            n_jobs=1,
        )
        labels = model.fit_predict(matrix)
    return np.asarray(labels, dtype=np.int32)


def group_indices(labels: np.ndarray) -> dict[int, np.ndarray]:
    """Member row numbers for each family, family id ascending.

    One argsort, then slices. A boolean mask per family would rescan
    every label for every family. Noise sorts first (it is negative) and
    is skipped. mergesort is stable, so within a family the rows stay in
    archive order. Later, an equal cosine keeps the earlier row.
    """
    labels = np.asarray(labels)
    order = np.argsort(labels, kind="mergesort")
    ordered = labels[order]
    if ordered.size == 0:
        return {}
    change = np.flatnonzero(ordered[1:] != ordered[:-1]) + 1
    starts = np.concatenate((np.zeros(1, dtype=int), change))
    ends = np.concatenate((change, np.array([ordered.size], dtype=int)))
    groups: dict[int, np.ndarray] = {}
    for start, end in zip(starts, ends):
        family_id = int(ordered[start])
        if family_id < 0:
            continue
        groups[family_id] = order[start:end].copy()
    return groups


def family_centroids(emb: np.ndarray, labels: np.ndarray) -> tuple[np.ndarray, list[int], list[int]]:
    """Unit-length mean of each family's original vectors.

    The mean is accumulated in float64. A float32 sum of a large family
    would drift, and the saved row has to be safe to dot with a query.
    A zero mean (members that cancel) has no direction. The first member
    with a length is used instead, and the family id is returned in the
    third value so the report can say so. If every member is zero, the
    row is e1: the file stays unit length, and the id is still reported.
    That case is not expected for these embeddings.
    """
    groups = group_indices(labels)
    family_ids = sorted(groups)
    dim = int(emb.shape[1])
    centroids = np.zeros((len(family_ids), dim), dtype=np.float64)
    degenerate: list[int] = []
    for row, family_id in enumerate(family_ids):
        members = groups[family_id]
        block = np.asarray(emb[members], dtype=np.float64)
        total = block.sum(axis=0)
        norm = float(np.linalg.norm(total))
        if norm > 0.0:
            centroids[row] = total / norm
            continue
        degenerate.append(family_id)
        replacement = None
        for vector in block:
            member_norm = float(np.linalg.norm(vector))
            if member_norm > 0.0:
                replacement = vector / member_norm
                break
        if replacement is None:
            replacement = np.zeros(dim, dtype=np.float64)
            replacement[0] = 1.0
        centroids[row] = replacement
    if len(centroids):
        # A second normalisation. The division above is already unit in
        # exact arithmetic; this absorbs a last rounding so a dot product
        # against the saved row is a cosine.
        norms = np.linalg.norm(centroids, axis=1, keepdims=True)
        centroids = centroids / np.maximum(norms, 1e-12)
    return centroids, family_ids, degenerate


def distinct_texts(member_ids: np.ndarray, texts: list[str], k: int) -> list[str]:
    """First k unique claim strings, in the order given.

    member_ids is closest-first. A repeated wording is the same example;
    showing it twice would crowd out the next real variant.
    """
    chosen: list[str] = []
    seen: set[str] = set()
    for idx in member_ids:
        text = " ".join(str(texts[int(idx)]).split())
        if not text or text in seen:
            continue
        seen.add(text)
        chosen.append(text)
        if len(chosen) >= k:
            break
    return chosen


def closest_and_cosines(
    emb: np.ndarray,
    labels: np.ndarray,
    centroids: np.ndarray,
    family_ids: list[int],
    texts: list[str],
    k: int,
) -> tuple[dict[int, list[str]], np.ndarray]:
    """Per family, the k closest distinct claims, and every member cosine.

    The cosine uses the original vectors. Both sides are compared as
    cosine, not as a raw dot: the centroid is unit length, and dividing
    by the member norm keeps a drifted row honest. The pooled array is
    what the 10th percentile is computed on. Noise claims are absent.
    """
    groups = group_indices(labels)
    n_members = int(sum(len(groups[family_id]) for family_id in family_ids))
    pooled = np.empty(n_members, dtype=np.float64)
    cursor = 0
    examples: dict[int, list[str]] = {}
    id_to_row = {family_id: row for row, family_id in enumerate(family_ids)}
    for family_id in family_ids:
        members = groups[family_id]
        centroid = centroids[id_to_row[family_id]]
        block = np.asarray(emb[members], dtype=np.float64)
        member_norms = np.linalg.norm(block, axis=1)
        dots = block @ centroid
        cosines = dots / np.maximum(member_norms, 1e-12)
        pooled[cursor : cursor + cosines.size] = cosines
        cursor += cosines.size
        # mergesort is stable. members are already in archive order, so
        # two equal cosines keep the earlier article.
        order = np.argsort(-cosines, kind="mergesort")
        examples[family_id] = distinct_texts(members[order], texts, k)
    return examples, pooled[:cursor]


def match_threshold(cosines: np.ndarray) -> float:
    """The app cutoff. See MATCH_HOWTO."""
    if int(cosines.size) == 0:
        raise ValueError("no clustered members")
    return float(np.percentile(np.asarray(cosines, dtype=np.float64), MATCH_PERCENTILE, method="linear"))


def keyword_name(words: list[str], family_id: int) -> str:
    """At most 6 c-TF-IDF tokens, or a numbered fallback.

    Lower case is deliberate. Title case would turn the token "rbi"
    into "Rbi", which is not a name anyone uses. The numbered fallback
    is for a family whose claims were empty after the stoplist.
    """
    kept = [word for word in words if word][:KEYWORD_K]
    if not kept:
        return f"family {family_id}"
    return " ".join(kept)


def family_keywords(claims: list[str], labels: np.ndarray, top_k: int = KEYWORD_K) -> dict[int, list[str]]:
    """Top c-TF-IDF tokens per family. See CHOICES for the formula.

    The count matrix is documents by vocabulary, sparse. It is not a
    similarity matrix. Families are summed with one sparse multiply
    rather than a Python loop over claims.
    """
    labels = np.asarray(labels)
    groups = group_indices(labels)
    family_ids = sorted(groups)
    if not family_ids:
        return {}
    vectorizer = CountVectorizer(
        lowercase=True,
        token_pattern=r"(?u)\b[a-zA-Z0-9]{2,}\b",
        stop_words=sorted(STOPWORDS),
        min_df=2,
    )
    texts = [str(claim) if claim is not None else "" for claim in claims]
    try:
        counts = vectorizer.fit_transform(texts)
    except ValueError:
        return {family_id: [] for family_id in family_ids}
    vocab = np.asarray(vectorizer.get_feature_names_out())
    index = {family_id: row for row, family_id in enumerate(family_ids)}
    mapped = np.full(len(labels), -1, dtype=np.int32)
    for family_id, member_ids in groups.items():
        mapped[member_ids] = index[family_id]
    valid = np.flatnonzero(mapped >= 0)
    grouping = sparse.csr_matrix(
        (np.ones(valid.size, dtype=np.float64), (mapped[valid], valid)),
        shape=(len(family_ids), len(labels)),
    )
    class_counts = (grouping @ counts).tocsr()
    row_sums = np.asarray(class_counts.sum(axis=1)).ravel()
    # Includes the noise claims. A word that is everywhere, including
    # outside every family, is not a family word.
    background = np.asarray(counts.sum(axis=0)).ravel()
    positive = row_sums[row_sums > 0]
    average = float(positive.mean()) if positive.size else 0.0
    idf = np.log(1.0 + average / np.maximum(background, 1.0))
    keywords: dict[int, list[str]] = {}
    for row, family_id in enumerate(family_ids):
        start, end = class_counts.indptr[row], class_counts.indptr[row + 1]
        columns = class_counts.indices[start:end]
        data = class_counts.data[start:end]
        if row_sums[row] <= 0 or columns.size == 0:
            keywords[family_id] = []
            continue
        scores = (data / row_sums[row]) * idf[columns]
        keep = scores > 0
        scores = scores[keep]
        columns = columns[keep]
        if scores.size == 0:
            keywords[family_id] = []
            continue
        words = vocab[columns]
        # Last key is the primary key. Higher score first; equal scores
        # then alphabetical, which is what lexsort's first key does.
        order = np.lexsort((words, -scores))
        take = order[: min(top_k, order.size)]
        keywords[family_id] = [str(words[item]) for item in take]
    return keywords


def top_label(values: pd.Series) -> str:
    """Most common label. Alphabetical tie-break. Blank becomes (blank)."""
    text = values.fillna("").astype(str).str.strip()
    text = text.mask(text == "", "(blank)")
    counts = text.value_counts()
    if counts.empty:
        return "(blank)"
    best = int(counts.max())
    winners = sorted(str(label) for label, count in counts.items() if int(count) == best)
    return winners[0]


def resolved_years(frame: pd.DataFrame) -> tuple[pd.Series, dict]:
    """Year column, with date used only where year is missing.

    The memory build already stores year. Parsing every date would hide
    whether that column was complete. The count of fills is reported.
    """
    year = pd.to_numeric(frame["year"], errors="coerce")
    missing = int(year.isna().sum())
    filled = 0
    if missing:
        parsed = pd.to_datetime(frame["date"], errors="coerce", utc=True)
        need = year.isna()
        year = year.mask(need, parsed.dt.year)
        filled = int((need & year.notna()).sum())
    still = int(year.isna().sum())
    info = {
        "year_missing": missing,
        "year_filled_from_date": filled,
        "year_still_missing": still,
    }
    return year, info


def build_family_rows(
    meta: pd.DataFrame,
    labels: np.ndarray,
    keywords: dict[int, list[str]],
    examples: dict[int, list[str]],
) -> tuple[list[dict], dict]:
    """One dict per family. Names start as keyword names.

    The model pass overwrites the largest ones later. Building the
    keyword name first means a quota stop still leaves a name on every row.
    """
    years, year_info = resolved_years(meta)
    work = pd.DataFrame(
        {
            "family_id": np.asarray(labels, dtype=np.int32),
            "year": years.to_numpy(),
            "site": meta["site"].to_numpy(),
            "domain": meta["domain"].to_numpy(),
            "manipulation_type": meta["manipulation_type"].to_numpy(),
        }
    )
    clustered = work[work["family_id"] >= 0]
    rows: list[dict] = []
    for family_id, part in clustered.groupby("family_id", sort=True):
        fid = int(family_id)
        present = part["year"].dropna()
        words = list(keywords.get(fid, []))
        rows.append(
            {
                "family_id": fid,
                "name": keyword_name(words, fid),
                "name_source": "keywords",
                "size": int(len(part)),
                "first_year": int(present.min()) if len(present) else None,
                "last_year": int(present.max()) if len(present) else None,
                "n_distinct_years": int(present.nunique()) if len(present) else 0,
                "n_sites": int(part["site"].fillna("").astype(str).nunique()),
                "top_domain": top_label(part["domain"]),
                "top_manipulation_type": top_label(part["manipulation_type"]),
                "keywords": words,
                "examples": list(examples.get(fid, [])),
            }
        )
    return rows, year_info


def rank_comeback(rows: list[dict]) -> list[dict]:
    """Most distinct years, then larger, then smaller family id."""

    def key(row: dict):
        return (-int(row["n_distinct_years"]), -int(row["size"]), int(row["family_id"]))

    return sorted(rows, key=key)


def sample_families(family_ids: list[int], k: int = RANDOM_FAMILIES, seed: int = RANDOM_SEED) -> list[int]:
    """Seeded sample. The population is sorted before the draw.

    Generator(seed).choice is deterministic for a given array. Sorting
    first removes dependence on whatever order the caller happened to
    hold the ids in.
    """
    population = np.asarray(sorted(int(family_id) for family_id in family_ids), dtype=np.int64)
    if population.size == 0:
        return []
    take = min(int(k), int(population.size))
    rng = np.random.default_rng(seed)
    picked = rng.choice(population, size=take, replace=False)
    return [int(family_id) for family_id in picked]


def render_prompt(examples: list[str]) -> str:
    template = PROMPT_PATH.read_text(encoding="utf-8")
    if "__EXAMPLES__" not in template:
        raise RuntimeError("family_name_v1.txt is missing __EXAMPLES__")
    body = "\n".join(f"{number}. {text}" for number, text in enumerate(examples, start=1))
    return template.replace("__EXAMPLES__", body)


def name_largest_families(rows: list[dict], limit: int = NAME_LIMIT) -> dict:
    """One structured call for each of the largest families.

    Quota stops the loop. Any other failure keeps the keyword name on
    that row and continues: one bad name is not a reason to leave the
    other 99 unnamed. LLMQuotaError is a subclass of LLMError, so it
    has to be caught first or the loop would treat 'stop' as 'skip'.
    """
    from misinfo_agent.llm import (
        LLMError,
        LLMQuotaError,
        call_structured,
        get_usage,
        reset_usage,
    )

    reset_usage()
    ranked = sorted(rows, key=lambda row: (-int(row["size"]), int(row["family_id"])))
    targets = ranked[: int(limit)]
    print(f"naming {len(targets)} families", flush=True)
    named = 0
    quota = False
    errors: list[dict] = []
    short_prompts = 0
    for position, row in enumerate(targets, start=1):
        examples = list(row.get("examples") or [])[:EXAMPLE_K]
        if not examples:
            errors.append({"family_id": row["family_id"], "error": "no example claims"})
            continue
        if len(examples) < EXAMPLE_K:
            short_prompts += 1
        prompt = render_prompt(examples)
        try:
            result = call_structured(
                prompt,
                FamilyName,
                purpose="family_name",
                prompt_version="family_name_v1",
                temperature=0.0,
            )
        except LLMQuotaError as exc:
            quota = True
            errors.append({"family_id": int(row["family_id"]), "error": str(exc)})
            print(f"quota stop at family {row['family_id']}", flush=True)
            break
        except LLMError as exc:
            errors.append({"family_id": int(row["family_id"]), "error": str(exc)})
            continue
        row["name"] = result.name
        row["name_source"] = "gemini"
        named += 1
        if named % 10 == 0:
            print(f"named {named}", flush=True)
        # position is only here so a long run shows forward motion even
        # when names are failing validation and `named` is stuck.
        if position % 10 == 0 and named % 10 != 0:
            print(f"naming progress {position}/{len(targets)}", flush=True)
    cached = 0
    real = 0
    failed = 0
    retries = 0
    for record in get_usage():
        if record.get("purpose") != "family_name":
            continue
        if record.get("cached"):
            cached += 1
            continue
        if record.get("success"):
            real += 1
        else:
            failed += 1
        retries += int(record.get("retries") or 0)
    return {
        "attempted_limit": int(limit),
        "targets": len(targets),
        "named": named,
        "quota_stopped": quota,
        "short_prompts": short_prompts,
        "cached": cached,
        "real_calls": real,
        "failed_calls": failed,
        "schema_retries": retries,
        "gemini_calls_used": real + failed,
        "errors": errors,
    }


def rows_to_frame(rows: list[dict]) -> pd.DataFrame:
    records = []
    for row in rows:
        examples = list(row["examples"])
        record = {
            "family_id": int(row["family_id"]),
            "name": row["name"],
            "name_source": row["name_source"],
            "size": int(row["size"]),
            "first_year": row["first_year"],
            "last_year": row["last_year"],
            "n_distinct_years": int(row["n_distinct_years"]),
            "n_sites": int(row["n_sites"]),
            "top_domain": row["top_domain"],
            "top_manipulation_type": row["top_manipulation_type"],
            "keywords": " | ".join(row["keywords"]),
        }
        for slot in range(EXAMPLE_K):
            record[f"example_{slot + 1}"] = examples[slot] if slot < len(examples) else ""
        records.append(record)
    frame = pd.DataFrame.from_records(records)
    for column in ("first_year", "last_year"):
        frame[column] = pd.array(
            [pd.NA if value is None else int(value) for value in frame[column]],
            dtype="Int64",
        )
    return frame


def load_meta() -> pd.DataFrame:
    frame = pd.read_parquet(config.META_PARQUET_PATH, columns=list(COLUMNS))
    missing = [name for name in COLUMNS if name not in frame.columns]
    if missing:
        raise RuntimeError(f"meta.parquet is missing {missing}")
    return frame


def _package_version(name: str) -> str:
    try:
        from importlib.metadata import version

        return version(name)
    except Exception:
        return "unknown"


def _reduction_key(n_rows: int) -> dict:
    emb_path = config.EMB_NPY_PATH
    return {
        "version": REDUCTION_VERSION,
        "n_rows": int(n_rows),
        "emb_bytes": int(emb_path.stat().st_size) if emb_path.is_file() else None,
    }


def _limit_child_threads() -> None:
    """Set before the child is spawned, so its NumPy import sees the cap.

    Setting these inside the child function is too late: spawn imports
    this module, which imports NumPy, before the function runs.
    """
    for key in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "NUMBA_NUM_THREADS",
    ):
        os.environ[key] = "1"


def _load_cached_reduction(n_rows: int) -> dict | None:
    if not REDUCED_PATH.is_file() or not REDUCTION_PATH.is_file():
        return None
    try:
        payload = json.loads(REDUCTION_PATH.read_text(encoding="utf-8"))
        reduced = np.load(REDUCED_PATH)
    except (OSError, json.JSONDecodeError, ValueError):
        return None
    key = _reduction_key(n_rows)
    if any(payload.get(name) != value for name, value in key.items()):
        return None
    if int(reduced.shape[0]) != int(n_rows):
        return None
    payload = dict(payload)
    payload["reused"] = True
    payload["reduced"] = reduced
    print(
        f"reusing {payload.get('method')} layout {tuple(reduced.shape)}",
        flush=True,
    )
    return payload


def _save_reduction(reduced: np.ndarray, payload: dict) -> None:
    PATTERNS.mkdir(parents=True, exist_ok=True)
    writing = PATTERNS / "family_reduced_writing.npy"
    np.save(writing, np.asarray(reduced, dtype=np.float32))
    writing.replace(REDUCED_PATH)
    body = {key: value for key, value in payload.items() if key != "reduced"}
    REDUCTION_PATH.write_text(json.dumps(body, indent=2) + "\n", encoding="utf-8")


def _try_umap(n_rows: int) -> dict:
    """Fit UMAP in a child. Kill it if it passes the 25-minute cap.

    A numba loop does not notice a Python alarm. terminate() does.
    The parent does not load the 1024-d matrix while the child is
    working, so the two copies are not resident together.
    """
    import multiprocessing as mp

    err_path = PATTERNS / "family_umap_error.txt"
    if err_path.exists():
        err_path.unlink()
    _limit_child_threads()
    started = time.perf_counter()
    context = mp.get_context("spawn")
    proc = context.Process(
        target=_umap_fit_to_path,
        args=(str(config.EMB_NPY_PATH), str(REDUCED_PATH), str(err_path)),
    )
    proc.start()
    print(f"UMAP child pid={proc.pid} limit_s={UMAP_LIMIT_S}", flush=True)
    deadline = time.monotonic() + UMAP_LIMIT_S
    while proc.is_alive():
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        proc.join(min(60.0, remaining))
        if proc.is_alive():
            left = max(0.0, deadline - time.monotonic())
            print(f"UMAP still running, {left / 60:.1f} min before PCA", flush=True)
    if proc.is_alive():
        proc.terminate()
        proc.join(30)
        if proc.is_alive():
            proc.kill()
            proc.join(30)
        _discard_partial_layout()
        return {
            "ok": False,
            "reason": "UMAP exceeded 25 minutes and was terminated",
            "seconds": round(time.perf_counter() - started, 3),
        }
    seconds = round(time.perf_counter() - started, 3)
    if proc.exitcode != 0 or not REDUCED_PATH.is_file():
        reason = f"UMAP process exited {proc.exitcode}"
        if err_path.is_file():
            detail = err_path.read_text(encoding="utf-8").strip()
            if detail:
                reason = f"{reason}: {detail[:300]}"
            err_path.unlink()
        _discard_partial_layout()
        return {"ok": False, "reason": reason, "seconds": seconds}
    if err_path.exists():
        err_path.unlink()
    reduced = np.load(REDUCED_PATH)
    if reduced.shape != (n_rows, UMAP_COMPONENTS):
        _discard_partial_layout()
        return {
            "ok": False,
            "reason": f"UMAP wrote {tuple(reduced.shape)}, expected {(n_rows, UMAP_COMPONENTS)}",
            "seconds": seconds,
        }
    return {"ok": True, "reduced": reduced, "seconds": seconds}


def _discard_partial_layout() -> None:
    for path in (REDUCED_PATH, PATTERNS / "family_reduced_writing.npy"):
        if path.exists():
            path.unlink()


def pca_reduce(emb: np.ndarray) -> np.ndarray:
    """64-d randomized PCA. The specified fallback, not a second layout search.

    Randomized SVD is the solver sklearn uses when the component count is
    far below the rank. A full SVD of 52,099 by 1024 would be the slow
    path the fallback is meant to avoid. Seed 42 makes the draw repeatable.
    """
    from sklearn.decomposition import PCA
    from threadpoolctl import threadpool_limits

    with threadpool_limits(limits=1):
        model = PCA(n_components=PCA_COMPONENTS, svd_solver="randomized", random_state=42)
        reduced = model.fit_transform(emb)
    return np.asarray(reduced, dtype=np.float32)


def reduce_embeddings(n_rows: int) -> dict:
    cached = _load_cached_reduction(n_rows)
    if cached is not None:
        return cached
    PATTERNS.mkdir(parents=True, exist_ok=True)
    umap_try = _try_umap(n_rows)
    key = _reduction_key(n_rows)
    if umap_try["ok"]:
        payload = {
            **key,
            "method": "umap",
            "params": {
                "n_components": UMAP_COMPONENTS,
                "metric": "cosine",
                "n_neighbors": 15,
                "min_dist": 0.0,
                "random_state": 42,
                "n_jobs": 1,
                "compatibility_layout": True,
            },
            "seconds": umap_try["seconds"],
            "fallback": None,
            "umap_version": _package_version("umap-learn"),
            "reused": False,
            "reduced": umap_try["reduced"],
        }
        _save_reduction(umap_try["reduced"], payload)
        print(f"reduced with umap in {umap_try['seconds']}s shape={tuple(umap_try['reduced'].shape)}", flush=True)
        return payload
    print(f"UMAP fallback: {umap_try['reason']}", flush=True)
    started = time.perf_counter()
    emb = np.load(config.EMB_NPY_PATH)
    reduced = pca_reduce(emb)
    seconds = round(time.perf_counter() - started, 3)
    del emb
    payload = {
        **key,
        "method": "pca",
        "params": {
            "n_components": PCA_COMPONENTS,
            "svd_solver": "randomized",
            "random_state": 42,
        },
        "seconds": seconds,
        "umap_seconds": umap_try["seconds"],
        "fallback": umap_try["reason"],
        "umap_version": _package_version("umap-learn"),
        "reused": False,
        "reduced": reduced,
    }
    _save_reduction(reduced, payload)
    print(f"reduced with pca in {seconds}s shape={tuple(reduced.shape)}", flush=True)
    return payload


def _fit_once(reduced: np.ndarray, min_cluster_size: int, min_samples: int) -> dict:
    started = time.perf_counter()
    labels = cluster_reduced(reduced, min_cluster_size, min_samples)
    seconds = round(time.perf_counter() - started, 3)
    stats = cluster_stats(labels)
    stats.update(
        {
            "min_cluster_size": int(min_cluster_size),
            "min_samples": int(min_samples),
            "seconds": seconds,
            "score": round(run_score(stats), 6),
            "within_caps": within_caps(stats),
        }
    )
    print(
        f"run min_cluster_size={min_cluster_size} min_samples={min_samples} "
        f"families={stats['n_families']} unclustered={stats['pct_unclustered']:.2f}% "
        f"largest={stats['largest_family']} runtime_s={seconds}",
        flush=True,
    )
    return {"labels": labels, "stats": stats}


def fit_families(reduced: np.ndarray) -> dict:
    primary = _fit_once(reduced, PRIMARY_MIN_CLUSTER_SIZE, PRIMARY_MIN_SAMPLES)
    runs = [primary["stats"]]
    kept = primary
    which = "primary"
    if needs_retry(primary["stats"]):
        retry = _fit_once(reduced, RETRY_MIN_CLUSTER_SIZE, RETRY_MIN_SAMPLES)
        runs.append(retry["stats"])
        which = keep_which(primary["stats"], retry["stats"])
        kept = retry if which == "retry" else primary
    else:
        print("second fit not run: first fit is inside both caps", flush=True)
    stats = kept["stats"]
    print(
        f"families={stats['n_families']} unclustered={stats['pct_unclustered']:.2f}% "
        f"largest={stats['largest_family']} runtime_s={stats['seconds']}",
        flush=True,
    )
    return {"labels": kept["labels"], "stats": stats, "runs": runs, "kept": which}


def _jsonable(value):
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, float):
        return value
    return value


def save_assignments(article_ids: list[str], labels: np.ndarray) -> None:
    # Archive order, not sorted by family. Row i of this file is row i of
    # emb.npy. Sorting would break that alignment for anyone joining later.
    frame = pd.DataFrame(
        {
            "article_id": list(article_ids),
            "family_id": np.asarray(labels, dtype=np.int32),
        }
    )
    frame.to_parquet(ASSIGNMENTS_PATH, index=False)


def save_centroids(centroids: np.ndarray, family_ids: list[int]) -> float:
    saved = np.asarray(centroids, dtype=np.float64)
    np.save(CENTROIDS_PATH, saved)
    CENTROID_IDS_PATH.write_text(json.dumps([int(family_id) for family_id in family_ids]) + "\n", encoding="utf-8")
    if saved.size == 0:
        return 0.0
    norms = np.linalg.norm(saved, axis=1)
    return float(np.max(np.abs(norms - 1.0)))


def write_meta(payload: dict) -> None:
    META_PATH.write_text(json.dumps(_jsonable(payload), indent=2) + "\n", encoding="utf-8")


def _md_cell(value) -> str:
    return " ".join(str(value).split()).replace("|", "/")


def _year_span(row: dict) -> str:
    if row["first_year"] is None or row["last_year"] is None:
        return f"unknown ({int(row['n_distinct_years'])})"
    return f"{int(row['first_year'])}–{int(row['last_year'])} ({int(row['n_distinct_years'])})"


def _fmt_s(value) -> str:
    if value is None:
        return "n/a"
    return f"{float(value):.1f} s"


def write_report(report: dict) -> None:
    """The human write-up. The short block at the top is the run report.

    Test totals are not known here. The line stays as a marker the
    pytest step replaces. Everything else is filled from this run.
    """
    stats = report.get("stats") or {}
    gemini = report.get("gemini") or {}
    reduction = report.get("reduction") or {}
    rows = report.get("rows") or []
    ranked = rank_comeback(rows)
    top20 = ranked[:20]
    top10 = ranked[:10]
    sampled_ids = sample_families([row["family_id"] for row in rows])
    by_id = {row["family_id"]: row for row in rows}
    lines: list[str] = []
    lines.append("# Rumour families")
    lines.append("")
    lines.append("## Report")
    lines.append("")
    lines.append(
        f"- Runtime: {_fmt_s(report.get('total_s'))} "
        f"(reduction {_fmt_s(reduction.get('seconds'))}, "
        f"clustering {_fmt_s(report.get('cluster_s'))}, "
        f"naming {_fmt_s(report.get('naming_s'))})."
    )
    if stats:
        lines.append(
            f"- Families: {stats['n_families']}. Unclustered: {stats['pct_unclustered']:.2f}% "
            f"({stats['n_unclustered']} of {stats['n']}). "
            f"Largest family: {stats['largest_family']} "
            f"({100.0 * stats['largest_share']:.2f}% of claims)."
        )
    else:
        lines.append("- Families: not computed.")
    calls = gemini.get("gemini_calls_used")
    if calls is None:
        lines.append("- Gemini calls used: 0 (naming did not run).")
    else:
        lines.append(
            f"- Gemini calls used: {calls} "
            f"(non-cached call_structured invocations; "
            f"{gemini.get('real_calls', 0)} succeeded, "
            f"{gemini.get('failed_calls', 0)} failed, "
            f"{gemini.get('cached', 0)} cache hits, "
            f"{gemini.get('schema_retries', 0)} schema retries on top). "
            f"Named {gemini.get('named', 0)} of {gemini.get('targets', 0)} targeted families. "
            f"Quota stop: {'yes' if gemini.get('quota_stopped') else 'no'}."
        )
    lines.append(
        "- Top 10 families by comeback years (n_distinct_years, the number of "
        "distinct calendar years the family was fact-checked):"
    )
    if not top10:
        lines.append("  - none")
    for rank, row in enumerate(top10, start=1):
        lines.append(
            f"  {rank}. {_md_cell(row['name'])} — size {row['size']}, "
            f"{_year_span(row)}, {_md_cell(row['top_domain'])}, "
            f"{_md_cell(row['top_manipulation_type'])}."
        )
    lines.append("- Tests: pending.")
    fatal = report.get("fatal")
    notes = list(report.get("notes") or [])
    if fatal:
        notes.append(fatal)
    if reduction.get("fallback"):
        notes.insert(0, f"Reduction fallback: {reduction['fallback']}")
    if gemini.get("quota_stopped"):
        notes.append("Gemini quota stopped naming. Remaining targeted families kept keyword names.")
    if notes:
        lines.append("- Failures: " + " ".join(notes))
    else:
        lines.append("- Failures: none.")
    lines.append("")
    lines.append(
        "Labels on domain and manipulation type are Gemini-made (Prompt A) and not yet "
        "human-validated. A family name is a title for a storyline, not a verdict."
    )
    lines.append("")
    lines.append("## Choices")
    lines.append("")
    for title, body in CHOICES:
        lines.append(f"**{title}.** {body}")
        lines.append("")
    lines.append("## Method")
    lines.append("")
    lines.append(
        "The input is `data/memory/emb.npy`, unit-length BGE-M3 vectors, row-aligned "
        "with `data/memory/meta.parquet`. The vectors are reduced, then clustered with "
        "`sklearn.cluster.HDBSCAN`. Each family is summarised from its members: size, "
        "years, sites, the most common domain, the most common manipulation type, six "
        "c-TF-IDF keywords, and the claims closest to the centroid. The centroid is the "
        "unit-length mean of the members' original 1024-d vectors. The 100 largest "
        "families are named with `misinfo_agent/prompts/family_name_v1.txt` through "
        "`llm.call_structured`. Every other family keeps the keyword name."
    )
    lines.append("")
    lines.append("The match threshold for the app is in `data/patterns/family_meta.json`.")
    lines.append("")
    lines.append(MATCH_HOWTO)
    lines.append("")
    lines.append("## Parameters")
    lines.append("")
    method = reduction.get("method") or "not run"
    lines.append(f"- Reduction: {method}. Parameters: `{json.dumps(reduction.get('params') or {})}`.")
    lines.append(f"- Reduction runtime: {_fmt_s(reduction.get('seconds'))}. Reused from disk: {reduction.get('reused')}.")
    if reduction.get("fallback"):
        lines.append(f"- UMAP was not kept: {reduction['fallback']}.")
    lines.append(
        f"- UMAP package: {_package_version('umap-learn')}. "
        f"scikit-learn: {_package_version('scikit-learn')}. "
        f"numpy: {_package_version('numpy')}."
    )
    lines.append(
        "- HDBSCAN: Euclidean, cluster_selection_method eom, allow_single_cluster True, "
        "copy True, n_jobs 1. First fit min_cluster_size 15, min_samples 5. "
        "Retry, only if a cap is missed: min_cluster_size 10, min_samples 3."
    )
    lines.append(f"- Claims read: {report.get('n_claims')}. Embedding shape: {report.get('emb_shape')}.")
    year_info = report.get("year_info") or {}
    if year_info:
        lines.append(
            f"- Years filled from date: {year_info.get('year_filled_from_date', 0)}. "
            f"Years still missing: {year_info.get('year_still_missing', 0)}."
        )
    lines.append(f"- Norm drift recorded for the saved centroids (max |‖c‖ − 1|): {report.get('centroid_drift')}.")
    if report.get("degenerate"):
        lines.append(f"- Degenerate centroids (no direction in the mean): {report['degenerate']}.")
    lines.append("")
    lines.append("## Clustering runs")
    lines.append("")
    runs = report.get("runs") or []
    if not runs:
        lines.append("No fit completed.")
    for run in runs:
        lines.append(
            f"- min_cluster_size {run['min_cluster_size']}, min_samples {run['min_samples']}: "
            f"{run['n_families']} families, {run['pct_unclustered']:.2f}% unclustered, "
            f"largest {run['largest_family']} ({100.0 * run['largest_share']:.2f}%), "
            f"score {run['score']}, within caps: {run['within_caps']}, "
            f"runtime {_fmt_s(run['seconds'])}."
        )
    if report.get("kept"):
        lines.append(f"- Kept: {report['kept']}.")
    lines.append("")
    lines.append("## Gemini")
    lines.append("")
    if not gemini:
        lines.append("Naming did not run.")
    else:
        lines.append(
            f"Targeted {gemini.get('targets')} families (limit {gemini.get('attempted_limit')}). "
            f"Gemini calls used: {gemini.get('gemini_calls_used')}. "
            f"This count is call_structured invocations that were not cache hits, "
            f"successes and failures together. Schema retries ({gemini.get('schema_retries')}) "
            f"are extra attempts inside those invocations and are not a second family. "
            f"Cache hits: {gemini.get('cached')}. "
            f"Names accepted: {gemini.get('named')}. "
            f"Prompts with fewer than 8 distinct claims: {gemini.get('short_prompts')}. "
            f"Quota stop: {'yes' if gemini.get('quota_stopped') else 'no'}."
        )
        errors = gemini.get("errors") or []
        if errors:
            lines.append("")
            lines.append("Calls that did not produce a name:")
            lines.append("")
            for item in errors[:30]:
                lines.append(f"- family {item['family_id']}: {_md_cell(item['error'])}")
            if len(errors) > 30:
                lines.append(f"- {len(errors) - 30} more not listed.")
    lines.append("")
    lines.append("## Top 20 families by distinct years")
    lines.append("")
    lines.append("Comeback years is n_distinct_years. Top trick is manipulation_type.")
    lines.append("")
    lines.append("| rank | family_id | name | size | years | top domain | top trick |")
    lines.append("| --- | --- | --- | --- | --- | --- | --- |")
    for rank, row in enumerate(top20, start=1):
        lines.append(
            f"| {rank} | {row['family_id']} | {_md_cell(row['name'])} | {row['size']} | "
            f"{_year_span(row)} | {_md_cell(row['top_domain'])} | "
            f"{_md_cell(row['top_manipulation_type'])} |"
        )
    if not top20:
        lines.append("|  |  |  |  |  |  |  |")
    lines.append("")
    lines.append("## 20 random families")
    lines.append("")
    lines.append(
        f"Drawn with `numpy.random.default_rng({RANDOM_SEED})` from the sorted family ids, "
        f"without replacement. {len(sampled_ids)} families are listed"
        + (" (fewer than 20 exist)." if len(sampled_ids) < RANDOM_FAMILIES else ".")
        + " The five claims are the five distinct wordings closest to the family centroid. "
        "The last column is empty on purpose."
    )
    lines.append("")
    lines.append("| family_id | name | size | example claim | One storyline? (yes/no) |")
    lines.append("| --- | --- | --- | --- | --- |")
    for family_id in sampled_ids:
        row = by_id[family_id]
        examples = list(row["examples"])[:RANDOM_EXAMPLES] or ["(no claim text)"]
        for text in examples:
            lines.append(
                f"| {row['family_id']} | {_md_cell(row['name'])} | {row['size']} | "
                f"{_md_cell(text)} |  |"
            )
    if not sampled_ids:
        lines.append("|  |  |  |  |  |")
    lines.append("")
    DOC_PATH.write_text("\n".join(lines), encoding="utf-8")


def _empty_report() -> dict:
    return {
        "total_s": None,
        "reduction": {},
        "stats": {},
        "runs": [],
        "kept": None,
        "cluster_s": None,
        "naming_s": None,
        "gemini": {},
        "rows": [],
        "notes": [],
        "fatal": None,
        "n_claims": None,
        "emb_shape": None,
        "year_info": {},
        "centroid_drift": None,
        "degenerate": [],
    }


def median_member_cosines(
    emb: np.ndarray,
    labels: np.ndarray,
    centroids: np.ndarray,
    family_ids: list[int],
) -> dict[int, float]:
    """Median cosine of each family's members to its own centroid.

    Same cosine as the match threshold: the original 1024-d vector, not
    the 10-d layout, and not a pairwise matrix. One family at a time, so
    the largest block is a few hundred rows by 1024.
    """
    groups = group_indices(labels)
    id_to_row = {family_id: row for row, family_id in enumerate(family_ids)}
    medians: dict[int, float] = {}
    for family_id in family_ids:
        members = groups[family_id]
        centroid = np.asarray(centroids[id_to_row[family_id]], dtype=np.float64)
        block = np.asarray(emb[members], dtype=np.float64)
        member_norms = np.linalg.norm(block, axis=1)
        cosines = (block @ centroid) / np.maximum(member_norms, 1e-12)
        medians[int(family_id)] = float(np.median(cosines))
    return medians


def choose_tightness_cutoff(medians: dict[int, float]) -> tuple[float, dict]:
    """A cutoff the mixed families mostly fail and the single-story ones mostly pass.

    A family passes when its median is >= the cutoff. Candidates are the
    audited medians and the midpoint between each consecutive pair, so
    the cut can sit between a mixed family and a tight one. The score is
    (mixed families strictly below) / 5 + (single-story families at or
    above) / 15. Ties take the higher cutoff: a family only as tight as
    a mixed one is not shown.
    """
    audited = list(AUDITED_NO) + list(AUDITED_YES)
    missing = [family_id for family_id in audited if family_id not in medians]
    if missing:
        raise KeyError(f"audited family missing from the medians: {missing}")
    ordered = sorted(float(medians[family_id]) for family_id in audited)
    candidates = set(ordered)
    for left, right in zip(ordered, ordered[1:]):
        if right > left:
            candidates.add((left + right) / 2.0)
    best_key = None
    best_cutoff = ordered[0]
    best_no = 0
    best_yes = 0
    for cutoff in candidates:
        no_below = sum(medians[family_id] < cutoff for family_id in AUDITED_NO)
        yes_above = sum(medians[family_id] >= cutoff for family_id in AUDITED_YES)
        # Higher cutoff wins a tie. A family that only matches a mixed
        # family's tightness stays hidden.
        key = (no_below / len(AUDITED_NO) + yes_above / len(AUDITED_YES), no_below, yes_above, cutoff)
        if best_key is None or key > best_key:
            best_key = key
            best_cutoff = float(cutoff)
            best_no = int(no_below)
            best_yes = int(yes_above)
    detail = {
        "no_below": best_no,
        "no_total": len(AUDITED_NO),
        "yes_above": best_yes,
        "yes_total": len(AUDITED_YES),
        "no_below_ids": [family_id for family_id in AUDITED_NO if medians[family_id] < best_cutoff],
        "no_above_ids": [family_id for family_id in AUDITED_NO if medians[family_id] >= best_cutoff],
        "yes_below_ids": [family_id for family_id in AUDITED_YES if medians[family_id] < best_cutoff],
    }
    return best_cutoff, detail


def run_tightness() -> int:
    """Write family_tightness.csv and store the cutoff on family_meta.json.

    Does not refit UMAP or HDBSCAN and does not call a model. The
    assignments and the centroids already on disk are the families.
    """
    needed = (ASSIGNMENTS_PATH, CENTROIDS_PATH, CENTROID_IDS_PATH, META_PATH)
    missing = [path.name for path in needed if not path.is_file()]
    if missing or not config.EMB_NPY_PATH.is_file():
        print(f"tightness needs the saved families and emb.npy; missing {missing}", flush=True)
        return 1
    emb = np.load(config.EMB_NPY_PATH, mmap_mode="r")
    labels = pd.read_parquet(ASSIGNMENTS_PATH, columns=["family_id"])["family_id"].to_numpy()
    if int(labels.shape[0]) != int(emb.shape[0]):
        print("claim_families rows do not match emb.npy", flush=True)
        return 1
    centroids = np.load(CENTROIDS_PATH)
    family_ids = [int(item) for item in json.loads(CENTROID_IDS_PATH.read_text(encoding="utf-8"))]
    if len(family_ids) != int(centroids.shape[0]):
        print("centroid ids do not match centroid rows", flush=True)
        return 1
    medians = median_member_cosines(emb, labels, centroids, family_ids)
    cutoff, detail = choose_tightness_cutoff(medians)
    rows = [{"family_id": family_id, "median_cosine": medians[family_id]} for family_id in sorted(medians)]
    pd.DataFrame(rows).to_csv(TIGHTNESS_PATH, index=False)
    n_pass = sum(value >= cutoff for value in medians.values())
    how = (
        "Median cosine of each family's members to its own unit centroid, "
        "on the original 1024-d vectors (dot / member norm). A family passes "
        "when that median is >= tightness_cutoff. The cutoff maximises "
        "(audited mixed families strictly below)/5 + (audited single-story "
        "families at or above)/15, on the 20 families marked in "
        "docs/rumour_families.md. Ties take the higher cutoff."
    )
    meta = json.loads(META_PATH.read_text(encoding="utf-8"))
    meta["tightness_cutoff"] = cutoff
    meta["tightness_how"] = how
    meta["n_families_passing_tightness"] = int(n_pass)
    meta["tightness_audited"] = {
        "no_below": detail["no_below"],
        "no_total": detail["no_total"],
        "yes_above": detail["yes_above"],
        "yes_total": detail["yes_total"],
        "no_still_passing": detail["no_above_ids"],
        "yes_failing": detail["yes_below_ids"],
    }
    META_PATH.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"cutoff={cutoff:.6f} pass={n_pass}/{len(medians)}", flush=True)
    print(
        f"audited no below={detail['no_below']}/{detail['no_total']} "
        f"still passing={detail['no_above_ids']}",
        flush=True,
    )
    print(
        f"audited yes above={detail['yes_above']}/{detail['yes_total']} "
        f"failing={detail['yes_below_ids']}",
        flush=True,
    )
    for family_id in list(AUDITED_NO) + list(AUDITED_YES):
        mark = "no" if family_id in AUDITED_NO else "yes"
        relation = "below" if medians[family_id] < cutoff else "pass"
        print(f"  {family_id} {mark} median={medians[family_id]:.4f} {relation}", flush=True)
    print(f"wrote {TIGHTNESS_PATH}", flush=True)
    return 0


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Build rumour families, or score their tightness.")
    parser.add_argument(
        "--tightness",
        action="store_true",
        help="Write family_tightness.csv from the saved families. Does not refit or call a model.",
    )
    args = parser.parse_args(argv)
    if args.tightness:
        return run_tightness()
    report = _empty_report()
    started = time.perf_counter()
    code = 0
    try:
        PATTERNS.mkdir(parents=True, exist_ok=True)
        print("loading meta and embeddings index", flush=True)
        meta = load_meta()
        n_rows = int(len(meta))
        report["n_claims"] = n_rows
        reduction = reduce_embeddings(n_rows)
        report["reduction"] = {key: value for key, value in reduction.items() if key != "reduced"}
        reduced = reduction["reduced"]
        if int(reduced.shape[0]) != n_rows:
            raise RuntimeError(f"reduced rows {reduced.shape[0]} != meta rows {n_rows}")
        print("loading original vectors for centroids", flush=True)
        emb = np.load(config.EMB_NPY_PATH)
        if emb.shape[0] != n_rows:
            raise RuntimeError(f"emb rows {emb.shape[0]} != meta rows {n_rows}")
        report["emb_shape"] = [int(emb.shape[0]), int(emb.shape[1])]
        cluster_started = time.perf_counter()
        fitted = fit_families(reduced)
        report["cluster_s"] = round(time.perf_counter() - cluster_started, 3)
        # The printed runtime on the kept line is that fit alone. This
        # field is both fits, so the report does not hide a retry.
        report["stats"] = fitted["stats"]
        report["runs"] = fitted["runs"]
        report["kept"] = fitted["kept"]
        labels = fitted["labels"]
        del reduced
        claims = meta["primary_claim"].astype(str).tolist()
        print("keywords", flush=True)
        keywords = family_keywords(claims, labels)
        print("centroids", flush=True)
        centroids, family_ids, degenerate = family_centroids(emb, labels)
        report["degenerate"] = degenerate
        examples, cosines = closest_and_cosines(emb, labels, centroids, family_ids, claims, EXAMPLE_K)
        try:
            threshold = match_threshold(cosines)
        except ValueError:
            threshold = None
            report["notes"].append("No clustered members, so match_threshold is null.")
        rows, year_info = build_family_rows(meta, labels, keywords, examples)
        report["rows"] = rows
        report["year_info"] = year_info
        save_assignments(meta["article_id"].astype(str).tolist(), labels)
        report["centroid_drift"] = save_centroids(centroids, family_ids)
        naming_started = time.perf_counter()
        gemini = name_largest_families(rows)
        report["naming_s"] = round(time.perf_counter() - naming_started, 3)
        report["gemini"] = gemini
        frame = rows_to_frame(rows)
        frame.to_csv(SUMMARY_PATH, index=False)
        write_meta(
            {
                "match_threshold": threshold,
                "match_threshold_how": MATCH_HOWTO,
                "match_threshold_percentile": MATCH_PERCENTILE,
                "n_member_cosines": int(cosines.size),
                "n_claims": n_rows,
                "n_families": fitted["stats"]["n_families"],
                "n_unclustered": fitted["stats"]["n_unclustered"],
                "pct_unclustered": fitted["stats"]["pct_unclustered"],
                "largest_family": fitted["stats"]["largest_family"],
                "largest_share": fitted["stats"]["largest_share"],
                "kept": fitted["kept"],
                "runs": fitted["runs"],
                "reduction": report["reduction"],
                "gemini": {key: value for key, value in gemini.items() if key != "errors"},
                "gemini_errors": gemini["errors"][:30],
                "centroid_norm_max_abs_error": report["centroid_drift"],
                "degenerate_family_ids": degenerate,
                "year_info": year_info,
                "built_at": datetime.now(timezone.utc).isoformat(),
            }
        )
        print(
            f"wrote {ASSIGNMENTS_PATH.name} {SUMMARY_PATH.name} "
            f"{CENTROIDS_PATH.name} threshold={threshold}",
            flush=True,
        )
    except Exception as exc:
        traceback.print_exc()
        report["fatal"] = f"{type(exc).__name__}: {exc}"
        code = 1
    finally:
        report["total_s"] = round(time.perf_counter() - started, 3)
        try:
            write_report(report)
            print(f"wrote {DOC_PATH}", flush=True)
        except Exception:
            traceback.print_exc()
            code = 1
    return code


def _umap_fit_to_path(src: str, dest: str, err_path: str) -> None:
    """Child entry. Spawn re-imports this file; the main guard keeps that
    import from starting another reduction.

    Thread caps are already in the environment, set by the parent before
    spawn, so NumPy and Numba in this process stay on one thread.
    """
    try:
        import inspect

        import numpy as np
        import umap

        emb = np.load(src, mmap_mode="r")
        matrix = np.ascontiguousarray(emb, dtype=np.float32)
        kwargs = {
            "n_components": UMAP_COMPONENTS,
            "metric": "cosine",
            "n_neighbors": 15,
            "min_dist": 0.0,
            "random_state": 42,
            "verbose": True,
            # umap 0.6 warns that an unset flag will someday switch to a
            # new optimiser and a different layout. Pin the legacy
            # pipeline, which is what this version does when the flag is
            # omitted, so a later refit does not move the families.
            "compatibility_layout": True,
        }
        if "n_jobs" in inspect.signature(umap.UMAP.__init__).parameters:
            kwargs["n_jobs"] = 1
        reduced = umap.UMAP(**kwargs).fit_transform(matrix)
        out = np.ascontiguousarray(reduced, dtype=np.float32)
        writing = str(Path(dest).with_name("family_reduced_writing.npy"))
        np.save(writing, out)
        if not os.path.exists(writing):
            raise RuntimeError(f"UMAP save missed {writing}")
        os.replace(writing, dest)
    except Exception as exc:
        Path(err_path).write_text(f"{type(exc).__name__}: {exc}", encoding="utf-8")
        raise


if __name__ == "__main__":
    sys.exit(main())
