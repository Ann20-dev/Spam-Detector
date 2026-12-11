"""Helper functions shared by the notebook and any code that loads a saved model.

They live in a module (not inside the notebook) so a model saved with joblib
can be loaded from another script: pickle stores a reference to
``spam_features.extra_features`` and needs to be able to import it again.
"""

import re

import numpy as np
import pandas as pd

URL_PATTERN = re.compile(
    r"https?://|www\.|\b[a-z0-9-]+\.(?:com|net|org|biz|co\.uk)\b|\blink\b",
    re.IGNORECASE,
)
PHONE_PATTERN = re.compile(r"\b\d{5,}\b|\b0\d{3}[ -]?\d{3}[ -]?\d{4}\b")
MONEY_PATTERN = re.compile(r"[£$€]\s?\d|\b\d+\.\d{2}\b|\b\d+p\b", re.IGNORECASE)

EXTRA_FEATURE_NAMES = np.array(["has_url", "has_phone_number", "has_money_amount"])


def normalize_for_grouping(text):
    """Make near-identical messages look the same, so they can be grouped.

    Ignores case, extra spaces and the exact numbers in a message, so spam
    templates that differ only in a phone number or prize code end up in the
    same group.
    """
    text = text.casefold()
    text = re.sub(r"\d+", "0", text)
    return re.sub(r"\s+", " ", text).strip()


def extra_features(texts):
    """Return one row per message with 0/1 flags for URLs, phone numbers and money."""
    texts = pd.Series(list(texts), dtype="string")
    return np.column_stack([
        texts.str.contains(URL_PATTERN).astype(int),
        texts.str.contains(PHONE_PATTERN).astype(int),
        texts.str.contains(MONEY_PATTERN).astype(int),
    ])


def extra_feature_names(transformer, input_features=None):
    """Names for the columns returned by ``extra_features`` (used by scikit-learn)."""
    return EXTRA_FEATURE_NAMES
