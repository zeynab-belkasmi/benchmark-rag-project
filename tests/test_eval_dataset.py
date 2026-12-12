"""Structure checks for the 50-question evaluation set (spec 7.1)."""
import json
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "data" / "eval_dataset.json"
SOURCES = ROOT / "corpus" / "SOURCES.md"


def _questions():
    return json.loads(DATASET.read_text(encoding="utf-8"))["questions"]


def test_split_matches_the_specification():
    """20 single-fact, 15 multi-passage, 10 relational/global, 5 no-answer."""
    types = Counter(q["type"] for q in _questions())
    assert types["factual"] == 20
    assert types["multi_passage"] == 15
    assert types["relational"] + types["global"] == 10
    assert types["no_answer"] == 5
    assert sum(types.values()) == 50


def test_ids_are_unique_and_fields_complete():
    qs = _questions()
    assert len({q["id"] for q in qs}) == len(qs)
    for q in qs:
        assert q["question"].strip() and q["reference_answer"].strip(), q["id"]


def test_reference_passages_point_to_corpus_documents():
    """Answerable questions cite at least one passage from a SOURCES.md document; no_answer cites none."""
    ids = set(re.findall(r"^\| ([A-Z]\d\d) \|", SOURCES.read_text(encoding="utf-8"), re.M))
    for q in _questions():
        if q["type"] == "no_answer":
            assert q["reference_passages"] == [], q["id"]
            continue
        assert q["reference_passages"], q["id"]
        for p in q["reference_passages"]:
            assert p["doc"] in ids, (q["id"], p["doc"])
            assert p["quote"].strip(), q["id"]
