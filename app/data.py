"""Dataset loading and tweet sentiment extraction."""
import os

import numpy as np
import pandas as pd

from .config import CACHE_FILE

REQUIRED = ["Date", "closing_price", "adj_close_price", "Tweets"]


def load_dataset(path, nrows):
    df = pd.read_csv(path, nrows=nrows)
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError("Dataset must contain the columns: " + ", ".join(REQUIRED)
                         + "\nMissing: " + ", ".join(missing))
    df.fillna(0, inplace=True)
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    return df


def get_analyzer():
    try:
        from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
    except ImportError:
        raise RuntimeError("vaderSentiment is not installed.\nRun:  pip install vaderSentiment")
    return SentimentIntensityAnalyzer()


def _load_nlp():
    """spaCy is optional - the pipeline still works without it."""
    try:
        import spacy
        return spacy.load("en_core_web_sm")
    except Exception:
        return None


def _read_cache(raw):
    if not os.path.exists(CACHE_FILE):
        return None
    try:
        cached = pd.read_csv(CACHE_FILE)
        n = len(raw)
        if len(cached) >= n and np.allclose(cached["close_price"].values[:n],
                                            raw["closing_price"].values, rtol=1e-6):
            return cached.head(n).reset_index(drop=True)
    except Exception:
        pass
    return None


def build_sentiment(raw, progress=None):
    """Return (DataFrame[Positive, Negative, Neutral, adj_price, close_price], source)."""
    cached = _read_cache(raw)
    if cached is not None:
        return cached, "cache"
    sia, nlp = get_analyzer(), _load_nlp()
    n, rows = len(raw), []
    for i, (close, adj, text) in enumerate(zip(raw["closing_price"], raw["adj_close_price"], raw["Tweets"])):
        text = str(text)
        if nlp is not None:
            text = nlp(text[:nlp.max_length - 1]).text
        s = sia.polarity_scores(text)
        rows.append([s["pos"], s["neg"], s["neu"], adj, close])
        if progress and i % 10 == 0:
            progress(i, n, f"Analysing tweets {i}/{n}")
    df = pd.DataFrame(rows, columns=["Positive", "Negative", "Neutral", "adj_price", "close_price"])
    try:
        os.makedirs(os.path.dirname(CACHE_FILE), exist_ok=True)
        df.to_csv(CACHE_FILE, index=False)
    except OSError:
        pass
    return df, "computed"
