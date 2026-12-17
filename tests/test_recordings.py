"""Provenance checks against the named run, independent of evals/latest.json."""

import json

from app.evals import render_markdown
from app.metrics import answer_coverage
from app.render import render_evals_page
from scripts.build_recordings import ARCHIVE, OUTPUT, recordings, render


def test_cards_are_reproducible_verbatim_and_the_missing_source_is_separate():
    assert OUTPUT.read_text(encoding="utf-8") == render()
    cards = recordings()["examples"]
    assert set(cards) == {"full", "partial", "refusal"}
    rows = json.loads(ARCHIVE.read_text(encoding="utf-8"))["answers"]["items"]
    for card in cards.values():
        row = rows[card["position"] - 1]
        assert (card["question"], card["answer"]) == (row["q"], row["answer"])
        assert card["context"] == row["context_articles"]
    partial = cards["partial"]
    assert partial["marker"] and partial["numbers"] == 4 and not partial["missingNumbers"]
    assert [(s["article"], s["read"], s["cited"]) for s in partial["evidence"]] == [
        ("138", True, True), ("241", False, False),
    ]
    assert "241" not in partial["context"]
    assert cards["refusal"]["marker"] and cards["refusal"]["evidence"] == []


def test_coverage_of_historic_run_and_rendering_without_regeneration():
    run = json.loads(ARCHIVE.read_text(encoding="utf-8"))
    rows = run["answers"]["items"]
    assert len(rows) == 50
    c = answer_coverage(rows)
    assert c["citations"] == dict(n=43, full=32, partial=7, none=4, any=39, extra=18)
    assert c["context"]["full"] == 32
    for key in ("multi_context", "multi_citations"):
        assert [c[key][k] for k in ("n", "full", "partial", "none")] == [9, 1, 7, 1]
    assert c["positive_refusals"] == dict(n=43, marker=5, pure=3, with_citations=2)
    assert c["negative_refusals"] == dict(n=7, marker=7, pure=6, with_citations=1)
    for result in (render_markdown(run), render_evals_page(run)):
        assert "для 32, часть для 7" in result
        assert "чистый отказ у 6" in result and "маркер со ссылками у 2" in result


def test_diversification_protects_pins_and_partial_articles(retriever, store):
    from dataclasses import replace
    from scripts.compare_context import diversify

    original = retriever.search("ст. 81", top_k=3)
    more = retriever.search("ст. 115", top_k=1)
    assert len(original) == 3 and all(h.pinned for h in original)
    full = store.build_context(original)
    assert diversify(original + more, 3, full) == original
    unpinned = [replace(h, pinned=False) for h in original]
    window = store.build_context(unpinned, full_article_chars=1)
    assert diversify(unpinned + more, 3, window) == unpinned
    assert diversify(unpinned + more, 3, full) == unpinned[:2] + more
