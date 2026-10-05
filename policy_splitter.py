import re

MIN_LEN = 40
MAX_LEN = 1200


def clean(text):
    return " ".join(text.split())


# lines that are page furniture and not policy text
PAGE_LINES = {"return to top", "back to top", "skip to content", "highlights", "view details", "learn more",
              "explore the policy", "print", "view printable version", "see previous versions"}


def reflow_wrapped_text(text):
    # text copied from a PDF-like page has a line break every 90 to 100 characters and no blank lines.
    # A short line ends a paragraph (or is a heading), and a bullet starts a new one.
    lines = [l.strip() for l in text.split("\n")]
    lengths = sorted(len(l) for l in lines if l)
    width = lengths[int(len(lengths) * 0.85)]
    out = []
    for line in lines:
        if line == "":
            out.append("")
            continue
        if re.match(r"^[\u25cf\u2022\u25e6\u25aa\u25a0]", line) and out and out[-1] != "":
            out.append("")
        out.append(line)
        if len(line) < 0.7 * width:
            out.append("")
    return "\n".join(out)


def looks_hard_wrapped(text):
    blocks = [b for b in re.split(r"\n\s*\n", text) if b.strip()]
    return text.count("\n") >= 40 and len(blocks) <= 3


def clean_page_text(text):
    if looks_hard_wrapped(text):
        text = reflow_wrapped_text(text)
    # removes page furniture from text copied from a web page
    blocks = []
    for block in re.split(r"\n\s*\n", text):
        lines = [l for l in block.split("\n") if l.strip().lower() not in PAGE_LINES]
        lines = [re.sub(r"\[\d+\]", "", l) for l in lines]
        lines = [l for l in lines if l.strip() != ""]
        if not lines:
            continue
        # a list of short questions is a table of contents, not policy text
        questions = [l for l in lines if l.strip().endswith("?") and len(l.strip()) < 90]
        if len(lines) >= 4 and len(questions) >= 0.8 * len(lines):
            continue
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


def is_heading(p):
    # a short piece without a sentence ending, or a short question such as "How do we share information?"
    if len(p) <= 80 and not re.search(r"[.!?:;\"\u201d)]$", p):
        return True
    return len(p) <= 90 and p.endswith("?")


def split_policy(text):
    paragraphs = [clean(p) for p in re.split(r"\n\s*\n", text) if p.strip()]

    # headings are joined to the next paragraph
    segments = []
    carry = ""
    for p in paragraphs:
        if is_heading(p):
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
