import re
from difflib import SequenceMatcher

# a quote counts as found when at least this share of its words match a stretch of the segment
FUZZY_THRESHOLD = 0.85


def normalize(text):
    text = re.sub(r"<[^>]+>", " ", text)
    text = text.replace("\u2019", "'").replace("\u2018", "'")
    text = text.replace("\u201c", '"').replace("\u201d", '"')
    text = text.replace("\u2013", "-").replace("\u2014", "-")
    text = text.lower()
    return " ".join(text.split())


def find_part(seg_norm, part):
    p = normalize(part)
    if p == "":
        return "empty", 0.0
    if p in seg_norm:
        return "normalized", 1.0

    seg_words = seg_norm.split()
    q_words = p.split()
    n = len(q_words)
    q_set = set(q_words)
    best = 0.0
    for i in range(max(1, len(seg_words) - n + 1)):
        window = seg_words[i:i + n]
        if len(set(window) & q_set) < 0.5 * len(q_set):
            continue
        r = SequenceMatcher(None, q_words, window).ratio()
        if r > best:
            best = r
    if best >= FUZZY_THRESHOLD:
        return "fuzzy", best
    return "not found", best


def check_quote(segment, quote):
    # returns (status, score). status is exact, normalized, fuzzy, not found or empty
    if quote.strip() == "":
        return "empty", 0.0
    if quote in segment:
        return "exact", 1.0

    seg_norm = normalize(segment)
    parts = [p for p in re.split(r"\.\.\.|\u2026", quote) if p.strip() != ""]
    results = [find_part(seg_norm, p) for p in parts]

    status = "normalized"
    score = 1.0
    for s, r in results:
        score = min(score, r)
        if s in ("not found", "empty"):
            status = "not found"
        elif s == "fuzzy" and status != "not found":
            status = "fuzzy"
    return status, score


def is_supported(status):
    return status in ("exact", "normalized", "fuzzy")
