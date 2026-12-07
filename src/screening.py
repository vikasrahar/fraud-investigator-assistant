"""Compares payee names with a sanctions list, allowing for small spelling differences."""
import re
from collections import defaultdict
from difflib import SequenceMatcher


def normalise(name):
    """Upper case, no punctuation, words in alphabetical order."""
    words = re.sub(r"[^A-Z0-9 ]", " ", str(name).upper()).split()
    return " ".join(sorted(words))


def build_index(sanctioned_names):
    index = defaultdict(set)
    for name in sanctioned_names:
        clean = normalise(name)
        for word in clean.split():
            if len(word) >= 3:
                index[word].add((clean, name))
                index["^" + word[:3]].add((clean, name))
    return index


def best_match(payee_name, index):
    """Return (score from 0 to 1, matching list name)."""
    clean = normalise(payee_name)
    candidates = set()
    for word in clean.split():
        if len(word) >= 3:
            candidates |= index.get(word, set())
            candidates |= index.get("^" + word[:3], set())
    best = (0.0, None)
    for other, original in candidates:
        score = SequenceMatcher(None, clean, other).ratio()
        if score > best[0] or (score == best[0] and best[1] and original < best[1]):
            best = (score, original)
    return best
