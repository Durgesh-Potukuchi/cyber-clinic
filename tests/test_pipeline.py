import sys
from pathlib import Path as _Path
sys.path.insert(0, str(_Path(__file__).resolve().parent.parent))
import os
import csv
import json
import shutil
import tempfile

import pandas as pd

import opp115_loader
import ec_loader
from evidence_validator import check_quote, is_supported
from policy_splitter import split_policy, clean_page_text

HERE = os.path.dirname(os.path.abspath(__file__))


def make_opp115_folder(root):
    # one tiny policy with three segments and three annotators
    name = "100_test.com"
    for folder in ("sanitized_policies", "annotations", "consolidation/threshold-0.5-overlap-similarity"):
        os.makedirs(os.path.join(root, folder))

    seg0 = "Heading <br> We collect your email. <br>"
    seg1 = "We share data with partners. <br>"
    seg2 = "We keep data for a year. <br>"
    with open(os.path.join(root, "sanitized_policies", name + ".html"), "w", encoding="utf-8") as f:
        f.write("|||".join([seg0, seg1, seg2]))

    quote = "We collect your email."
    start = seg0.index(quote)
    span = {"selectedText": quote, "startIndexInSegment": start, "endIndexInSegment": start + len(quote), "value": "Explicit"}
    empty = {"selectedText": "Not selected", "startIndexInSegment": -1, "endIndexInSegment": -1, "value": "Unspecified"}

    rows = [
        # segment 0: annotators 1 and 2 both say First Party Collection/Use
        ["1", "b", "1", "999", "0", "First Party Collection/Use", json.dumps({"Collection Mode": span}), "Not specified", "http://x"],
        ["2", "b", "2", "999", "0", "First Party Collection/Use", json.dumps({"Collection Mode": empty}), "Not specified", "http://x"],
        # segment 1: annotators 1 and 2 say Third Party, annotator 3 says Other
        ["3", "b", "1", "999", "1", "Third Party Sharing/Collection", json.dumps({"Action": empty}), "Not specified", "http://x"],
        ["4", "b", "2", "999", "1", "Third Party Sharing/Collection", json.dumps({"Action": empty}), "Not specified", "http://x"],
        ["5", "b", "3", "999", "1", "Other", json.dumps({"Other Type": empty}), "Not specified", "http://x"],
        # segment 2: only annotator 3 says Data Retention
        ["6", "b", "3", "999", "2", "Data Retention", json.dumps({"Retention Period": empty}), "Not specified", "http://x"],
        # a broken row that should be skipped
        ["7", "b"],
    ]
    with open(os.path.join(root, "annotations", name + ".csv"), "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows(rows)
    with open(os.path.join(root, "consolidation/threshold-0.5-overlap-similarity", name + ".csv"), "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow(["C1", "b", "1", "999", "0", "First Party Collection/Use", json.dumps({"Collection Mode": span}), "Not specified", "http://x"])
    return name, seg0, quote


# ------------------------------------------------------------------ OPP-115 loader
def test_segments_are_split_on_pipes():
    root = tempfile.mkdtemp()
    try:
        opp115_loader.ROOT = root
        name, seg0, quote = make_opp115_folder(root)
        segments = opp115_loader.get_segments(name)
        assert len(segments) == 3
        assert segments[0] == seg0
    finally:
        shutil.rmtree(root)


def test_annotations_are_parsed_and_broken_rows_skipped():
    root = tempfile.mkdtemp()
    try:
        opp115_loader.ROOT = root
        name, seg0, quote = make_opp115_folder(root)
        rows = opp115_loader.get_annotations(name, "raw")
        assert len(rows) == 6
        assert rows[0]["segment"] == 0 and rows[0]["annotator"] == "1"
        assert rows[4]["category"] == "Other"
        consolidated = opp115_loader.get_annotations(name, "0.5")
        assert consolidated[0]["id"].startswith("C")
    finally:
        shutil.rmtree(root)


def test_clean_removes_tags_and_extra_spaces():
    assert opp115_loader.clean("A <br>  <br> b   c") == "A b c"


def test_span_check_cases():
    segment = "Heading <br> We collect your email. <br>"
    quote = "We collect your email."
    start = segment.index(quote)
    good = {"selectedText": quote, "startIndexInSegment": start, "endIndexInSegment": start + len(quote)}
    assert opp115_loader.check_span(segment, good) == "exact"

    with_tags = {"selectedText": quote, "startIndexInSegment": start - 5, "endIndexInSegment": start + len(quote) + 5}
    assert opp115_loader.check_span(segment, with_tags) == "same after removing tags"

    nothing = {"selectedText": "Not selected", "startIndexInSegment": -1, "endIndexInSegment": -1}
    assert opp115_loader.check_span(segment, nothing) == "no span"

    elsewhere = {"selectedText": quote, "startIndexInSegment": 0, "endIndexInSegment": 5}
    assert opp115_loader.check_span(segment, elsewhere) == "found at other place"

    wrong = {"selectedText": "We delete everything", "startIndexInSegment": 0, "endIndexInSegment": 20}
    assert opp115_loader.check_span(segment, wrong) == "mismatch"


# ------------------------------------------------------------------ label rule (runs the real script)
def test_label_rule_needs_two_annotators():
    root = tempfile.mkdtemp()
    out = tempfile.mkdtemp()
    try:
        opp115_loader.ROOT = root
        make_opp115_folder(root)
        src = open(os.path.join(os.path.dirname(HERE), "build_segments_table.py"), encoding="utf-8").read()
        lines = [l for l in src.split("\n") if not l.startswith("PROCESSED = ")]
        src = "PROCESSED = " + repr(out) + "\n" + "\n".join(lines)
        exec(compile(src, "build_segments_table.py", "exec"), {"__name__": "test_run"})

        table = pd.read_csv(os.path.join(out, "opp115_segments.csv"))
        assert len(table) == 3
        assert table.loc[0, "First Party Collection/Use"] == 1
        assert table.loc[1, "Third Party Sharing/Collection"] == 1
        assert table.loc[1, "Other"] == 0           # only one annotator
        assert table.loc[2, "Data Retention"] == 0  # only one annotator
        assert table.loc[2, "n_labels"] == 0
        assert table["fold"].between(0, 4).all()
    finally:
        shutil.rmtree(root)
        shutil.rmtree(out)


# ------------------------------------------------------------------ EC loader
def test_ec_loader_fixes_line_breaks_and_bad_rows():
    folder = tempfile.mkdtemp()
    path = os.path.join(folder, "dataset.tsv")
    try:
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f, delimiter="\t", lineterminator="\r\n")
            w.writerow(["page_id", "text", "label", "Pattern Category"])
            w.writerow(["1", " Hurry! Only 2 left", "1", "Scarcity"])
            w.writerow(["2", "Hurry! Sale Ends In:\r\n\r\n02:59:50", "1", "Urgency"])
            w.writerow(["3", "Write a review", "0", "Not Dark Pattern"])
            w.writerow(["4", "label is wrong", "x", "Not Dark Pattern"])
            w.writerow(["5", "   ", "0", "Not Dark Pattern"])
        ec_loader.PATH = path
        df = ec_loader.load_ec()
        assert len(df) == 3
        assert df.loc[1, "text"] == "Hurry! Sale Ends In: 02:59:50"
        assert df.loc[0, "text"] == "Hurry! Only 2 left"
        assert set(df["label"]) == {0, 1}
    finally:
        shutil.rmtree(folder)


# ------------------------------------------------------------------ evidence validator
def test_validator_statuses():
    segment = "We may keep a record of that correspondence; details of your visits are stored."
    assert check_quote(segment, "keep a record of that correspondence")[0] == "exact"
    assert check_quote("Hello <br> World", "hello world")[0] == "normalized"
    assert check_quote(segment, "we MAY keep a record")[0] == "normalized"
    assert check_quote(segment, "We sell your data to everyone")[0] == "not found"
    assert check_quote(segment, "")[0] == "empty"
    assert check_quote(segment, "We may ... details of your visits")[0] in ("normalized", "fuzzy")


def test_validator_accepts_small_edits_in_long_quotes_only():
    segment = "You can opt out of marketing emails at any time by clicking the unsubscribe link in every message we send you."
    one_word_changed = "You can opt out of marketing emails at any time by clicking the cancel link in every message we send you."
    many_words_changed = "Customers may stop promotional newsletters whenever they like using the button in each email."
    assert is_supported(check_quote(segment, one_word_changed)[0])
    assert not is_supported(check_quote(segment, many_words_changed)[0])


# ------------------------------------------------------------------ policy splitter
def test_splitter_joins_headings_but_keeps_short_sentences():
    text = "Cookies\n\nWe use cookies to remember your preferences.\n\nWe use encryption to protect your data.\n\nWe share data with partners."
    segments = split_policy(text)
    assert len(segments) == 3
    assert segments[0].startswith("Cookies We use cookies")
    assert segments[1] == "We use encryption to protect your data."


def test_splitter_joins_question_headings():
    text = ("How long do we keep your information for?\n\nWe keep information until it is no longer needed to provide our services.\n\n"
            "How do we transfer information?\n\nWe transfer information to other countries.")
    segments = split_policy(text)
    assert len(segments) == 2
    assert segments[0].startswith("How long do we keep your information for? We keep")
    assert segments[1].startswith("How do we transfer information? We transfer")


def test_page_furniture_is_removed():
    text = ("Return to top\nHow long do we keep your information for?\nHighlights\n\n"
            "We keep information as long as we need it.[12]\n\n"
            "What do we collect?\nHow do we use it?\nHow do we share it?\nHow long do we keep it?\n\n"
            "We share data with partners.")
    cleaned = clean_page_text(text)
    assert "Return to top" not in cleaned and "Highlights" not in cleaned
    assert "[12]" not in cleaned
    assert "How do we use it?" not in cleaned       # the list of questions is dropped
    assert "We share data with partners." in cleaned
    segments = split_policy(cleaned)
    assert len(segments) == 2


def test_hard_wrapped_text_is_split_into_paragraphs():
    para = ("This paragraph is long enough that every line fills most of the page width and then wraps\n"
            "onto a second full line of text so that the reader sees a block of wrapped words that\n"
            "finally ends here.\n")
    text = "Some Heading\n" + (para + "Another Heading\n") * 15
    segments = split_policy(clean_page_text(text))
    assert len(segments) == 15
    assert segments[0].startswith("Some Heading This paragraph")
    assert segments[1].startswith("Another Heading This paragraph")


def test_long_heading_without_full_stop_is_joined():
    text = "Provide personalized services, including content and ads\n\nWe use the information we collect to tailor our services for you."
    segments = split_policy(text)
    assert len(segments) == 1
    assert segments[0].startswith("Provide personalized services")


def test_splitter_cuts_long_paragraphs():
    sentence = "This sentence describes one privacy practice in some detail. "
    text = sentence * 60
    segments = split_policy(text)
    assert len(segments) > 1
    assert all(len(s) <= 1300 for s in segments)


# ------------------------------------------------------------------ run everything
if __name__ == "__main__":
    failed = 0
    names = sorted(n for n in globals() if n.startswith("test_"))
    for name in names:
        try:
            globals()[name]()
            print("PASS", name)
        except Exception as e:
            failed += 1
            print("FAIL", name, "-", type(e).__name__, e)
    print()
    print("%d tests, %d failed" % (len(names), failed))
    raise SystemExit(1 if failed else 0)
