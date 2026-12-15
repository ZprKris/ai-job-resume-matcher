"""Shared text processing for training, baseline, and inference."""
import re

import numpy as np
from scipy import sparse
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer

TOKEN_PATTERN = r"(?u)\b[a-zA-Z][a-zA-Z0-9+#.\-]*"


def keywords(text):
    return {t.rstrip(".-") for t in re.findall(TOKEN_PATTERN, text.lower())
            if t not in ENGLISH_STOP_WORDS and len(t) > 1}


def keyword_details(resume, job):
    r, j = keywords(resume), keywords(job)
    return sorted(r & j), sorted(j - r)


def keyword_scores(frame):
    scores = []
    for resume, job in frame[["resume", "jd"]].itertuples(index=False, name=None):
        r, j = keywords(resume), keywords(job)
        scores.append(len(r & j) / max(len(j), 1))
    return np.asarray(scores)


class PairFeatures(TransformerMixin, BaseEstimator):
    """TF-IDF for both documents plus explicit pairwise interactions.

    Concatenation alone cannot express which terms two documents share in a
    linear model. Products, differences, and cosine similarity encode that.
    Vocabulary and IDF are learned exclusively from the training partition.
    """
    def __init__(self, max_features=8000):
        self.max_features = max_features

    def fit(self, X, y=None):
        self.vectorizer_ = TfidfVectorizer(
            lowercase=True, stop_words="english", ngram_range=(1, 2),
            token_pattern=TOKEN_PATTERN, max_features=self.max_features,
            sublinear_tf=True, dtype=np.float32,
        )
        self.vectorizer_.fit(list(X["resume"]) + list(X["jd"]))
        return self

    def transform(self, X):
        r = self.vectorizer_.transform(X["resume"])
        j = self.vectorizer_.transform(X["jd"])
        common = r.multiply(j)
        cosine = sparse.csr_matrix(np.asarray(common.sum(axis=1)))
        coverage = sparse.csr_matrix(keyword_scores(X).reshape(-1, 1))
        return sparse.hstack([r, j, common, abs(r - j), cosine, coverage], format="csr")
