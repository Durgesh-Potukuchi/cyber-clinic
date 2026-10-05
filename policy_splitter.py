import re

MIN_LEN = 40
MAX_LEN = 1200


def clean(text):
    return " ".join(text.split())


def split_policy(text):
    paragraphs = [clean(p) for p in re.split(r"\n\s*\n", text) if p.strip()]

    # short pieces without a sentence ending, such as headings, are joined to the next paragraph
    segments = []
    carry = ""
    for p in paragraphs:
        if len(p) < MIN_LEN and not re.search(r"[.!?:;]$", p):
            carry = (carry + " " + p).strip()
            continue
        segments.append((carry + " " + p).strip())
        carry = ""
    if carry:
        if segments:
            segments[-1] += " " + carry
        else:
            segments.append(carry)

    # very long paragraphs are cut at sentence ends
    result = []
    for seg in segments:
        if len(seg) <= MAX_LEN:
            result.append(seg)
            continue
        piece = ""
        for s in re.split(r"(?<=[.!?])\s+", seg):
            if piece and len(piece) + len(s) > MAX_LEN:
                result.append(piece)
                piece = s
            else:
                piece = (piece + " " + s).strip()
        if piece:
            result.append(piece)
    return result
