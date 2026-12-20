"""Provenance checks against the named run, independent of evals/latest.json."""

import json
import re
from html import unescape

import pytest

from app.evals import render_markdown
from app.metrics import answer_coverage
from app.render import render_evals_page
from scripts.build_recordings import ARCHIVE, INDEX, OUTPUT, START, recordings, render, render_index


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
    assert partial["marker"] and partial["numbers"] == partial["numbersFound"] == 4
    assert [(s["article"], s["read"], s["cited"]) for s in partial["evidence"]] == [
        ("138", True, True), ("241", False, False),
    ]
    assert "241" not in partial["context"]
    assert cards["refusal"]["marker"] and cards["refusal"]["evidence"] == []


def test_first_paint_matches_the_recording_even_without_javascript():
    page = INDEX.read_text(encoding="utf-8")
    data = recordings()
    assert render_index(page, data) == page
    assert page.index('<script src="./entry.js"></script>') < page.index("<body>")
    articles = re.findall(r'<article class="record" data-record="(\w+)">(.*?)</article>', page, re.S)
    assert [key for key, _ in articles] == ["full", "partial", "refusal"]
    for key, article in articles:
        card = data["examples"][key]
        question = re.search(r'<h2 data-id="record-question">(.*?)</h2>', article, re.S)[1]
        parts = re.findall(r'<p data-id="record-(?:short|rest)">(.*?)</p>', article, re.S)
        answer = "\n\n".join(unescape(re.sub(r"<[^>]*>", "", part)) for part in parts if part)
        assert (unescape(question), answer) == (card["question"], card["answer"])
        quotes = re.findall(r"<blockquote>(.*?)</blockquote>", article, re.S)
        assert [unescape(q.removeprefix("<p>").removesuffix("</p>").replace("</p><p>", "\n"))
                for q in quotes] == [s["quote"] for s in card["evidence"]]
        assert f'id="{key}"' in page and f'href="#{key}"' in page
    stale = page.replace(data["examples"]["partial"]["question"], "Outdated")
    assert stale != page and render_index(stale, data) == page
    with pytest.raises(ValueError):
        render_index(page.replace(START, ""), data)


def test_prerendered_answer_treats_saved_text_as_text_and_only_links_verified_sources():
    data = recordings()
    card = data["examples"]["partial"]
    card["answer"] = "<em>test</em> [ст. 138] [ст. 241]"
    card["evidence"][0]["quote"] = "Text <script>1</script>"
    page = render_index(INDEX.read_text(encoding="utf-8"), data)
    assert "&lt;em&gt;test&lt;/em&gt;" in page and "Text &lt;script&gt;1&lt;/script&gt;" in page
    assert 'data-source="source-138">[ст. 138]</button> [ст. 241]' in page
    assert 'data-source="source-241"' not in page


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


def test_metrics_tables_are_keyboard_scrollable_and_named():
    from html.parser import HTMLParser

    regions = []

    class Tables(HTMLParser):
        def handle_starttag(self, tag, attrs):
            attributes = dict(attrs)
            if tag == "div" and attributes.get("class") == "table-scroll":
                regions.append(attributes)

    run = json.loads(ARCHIVE.read_text(encoding="utf-8"))
    Tables().feed(render_evals_page(run))
    assert len(regions) == 5
    assert all(r["tabindex"] == "0" and r["role"] == "region" for r in regions)
    assert len({r["aria-label"] for r in regions if r["aria-label"].strip()}) == len(regions)


def test_recorded_numbers_reconcile_with_full_articles_without_rewriting_run():
    from app.checks import check_answer, saved_number_checks
    from app.chunking import chunk_corpus, load_corpus
    from app.context import ArticleStore
    from scripts.build_recordings import CORPUS

    run = json.loads(ARCHIVE.read_text(encoding="utf-8"))
    store = ArticleStore(chunk_corpus(load_corpus(CORPUS), 350))
    n = found = total = 0
    different = []
    for position, row in enumerate(run["answers"]["items"], 1):
        # The archive stores article IDs but not the exact windows. Compare
        # reconstruction from its own misses against a separate full-text check.
        reconstructed = saved_number_checks(row["answer"], row)
        context = [store.article(article) for article in row["context_articles"]]
        _, checks = check_answer(row["answer"], context)
        assert checks.numbers_total == row["numbers_total"]
        assert checks.numbers_missing == row["numbers_missing"]
        assert checks.to_json()["missing_by_line"] == reconstructed["missing_by_line"]
        assert checks.numbers_found == reconstructed["numbers_found"]
        if not row["no_answer"]:
            n += 1
            total += checks.numbers_total
            found += checks.numbers_found
            if checks.numbers_found != checks.numbers_total - len(checks.numbers_missing):
                different.append(position)
    assert (n, found, total) == (38, 127, 135)
    assert different == [6, 10, 26]
    for rendered in (render_markdown(run), render_evals_page(run)):
        assert "127 из 135 (94,1%)" in rendered and "130 из 135 (96,3%)" in rendered
        assert "в исходном отчёте до исправления" in rendered


def test_partial_example_includes_all_four_paragraphs_and_percentages():
    from scripts.build_recordings import CORPUS

    article = next(row for row in map(json.loads, CORPUS.read_text().splitlines()) if row["id"] == "TK-138")
    card = recordings()["examples"]["partial"]
    quote = card["evidence"][0]["quote"]
    assert quote == article["text"]
    assert [line[:2] for line in quote.splitlines()] == ["1.", "2.", "3.", "4."]
    assert "20 процентов" in quote and quote.count("50 процентов") == 2 and "70 процентов" in quote
