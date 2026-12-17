"""Offline BM25 comparison. No embeddings, API, file writes or answer generation."""

import json
from pathlib import Path

import numpy as np

from app.bm25 import BM25
from app.chunking import chunk_corpus, load_corpus
from app.context import ArticleStore
from app.embeddings import HashEmbedder
from app.index import Index, file_sha256
from app.metrics import first_relevant_rank, source_coverage
from app.retrieval import Retriever
from app.text import tokenize


def diversify(ranked, k, context):
    """Only replace duplicates of articles already included in full.

    Preserve the original order of all other hits, especially pinned hits and
    windows of long articles. Append one hit per unseen article, in rank order.
    """
    full = {a.doc_id for a in context if a.full}
    keep, spare, seen = [], [], set()
    for i, hit in enumerate(ranked[:k]):
        doc = hit.chunk.doc_id
        if doc in seen and doc in full and not hit.pinned:
            spare.append(i)
        else:
            keep.append(i)
        seen.add(doc)
    for i, hit in enumerate(ranked[k:], k):
        if not spare:
            break
        if hit.chunk.doc_id not in seen:
            keep.append(i)
            seen.add(hit.chunk.doc_id)
            spare.pop()
    return [ranked[i] for i in sorted(keep + spare)]


def compare():
    report = json.loads(Path("evals/latest.json").read_text(encoding="utf-8"))
    cfg = report["config"]
    k = cfg["top_k"]
    corpus = Path("data/corpus.jsonl")
    if file_sha256(corpus) != report["corpus"]["sha256"]:
        raise ValueError("Archived rankings belong to a different corpus")
    chunks = chunk_corpus(load_corpus(corpus), cfg["chunk_max_chars"])
    # The retriever requires an embedder even in BM25 mode. No vectors are used.
    embedder = HashEmbedder()
    index = Index({"embedding_model": embedder.name}, chunks, np.empty((len(chunks), 0)),
                  BM25([tokenize(c.index_text) for c in chunks]))
    retriever = Retriever(index, embedder, candidates=cfg["candidates"], mode="bm25",
                          article_router=cfg["article_router"])
    store = ArticleStore(chunks)

    def build(hits):
        return store.build_context(hits, cfg["context_max_chars"], cfg["full_article_chars"])

    rows = []
    for item in report["retrieval"]["items"]:
        ranked = retriever.search(item["q"], top_k=cfg["candidates"])
        distinct = list(dict.fromkeys(h.chunk.doc_id for h in ranked))
        if first_relevant_rank(distinct[:10], item["expected_ids"]) != item["rank"]["bm25"]:
            raise ValueError(f"Different BM25 baseline for {item['q']}")
        before = build(ranked[:k])
        after = build(diversify(ranked, k, before))
        if after[:len(before)] != before or sum(len(a.text) for a in after) > cfg["context_max_chars"]:
            raise ValueError("Existing evidence was lost or the character budget was exceeded")
        rows.append({
            "split": item["split"], "expected_ids": item["expected_ids"],
            "before": [a.doc_id for a in before], "after": [a.doc_id for a in after],
            "added_chars": sum(len(a.text) for a in after[len(before):]),
            "dense_candidates": item["main_top10"][:k],
        })
    summary = {}
    for split in ("dev", "test", "all"):
        group = [r for r in rows if split == "all" or r["split"] == split]
        multi = [r for r in group if len(r["expected_ids"]) > 1]
        summary[split] = {
            "all": {key: source_coverage(group, key) for key in ("before", "after")},
            "multi": {key: source_coverage(multi, key) for key in ("before", "after", "dense_candidates")},
            "added_chars": sum(r["added_chars"] for r in group),
        }
    return {"archive": report["generated_at"], "summary": summary, "rows": rows}


if __name__ == "__main__":
    print(json.dumps(compare(), ensure_ascii=False))
