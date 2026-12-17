"""Retrieval and answer metrics. Pure functions, no I/O."""

from __future__ import annotations

import math


def first_relevant_rank(ranked_ids: list[str], expected_ids: list[str]) -> int | None:
    """1-based rank of the first expected id in the ranking, or None."""
    expected = set(expected_ids)
    for rank, doc_id in enumerate(ranked_ids, start=1):
        if doc_id in expected:
            return rank
    return None


def all_found(found_ids: list[str], expected_ids: list[str]) -> bool:
    """Every expected id is present (multi-article questions need all of them)."""
    return set(expected_ids) <= set(found_ids)


def hit_at_k(ranks: list[int | None], k: int) -> float | None:
    if not ranks:
        return None
    return sum(1 for r in ranks if r is not None and r <= k) / len(ranks)


def mrr(ranks: list[int | None], depth: int = 10) -> float | None:
    if not ranks:
        return None
    return sum(1.0 / r for r in ranks if r is not None and r <= depth) / len(ranks)


def retrieval_summary(ranks: list[int | None]) -> dict:
    return {
        "n": len(ranks),
        "hit@1": hit_at_k(ranks, 1),
        "hit@3": hit_at_k(ranks, 3),
        "hit@5": hit_at_k(ranks, 5),
        "mrr@10": mrr(ranks, 10),
    }


def rate(flags: list[bool]) -> float | None:
    return sum(flags) / len(flags) if flags else None


def percentile(values: list[float], pct: float) -> float | None:
    """Nearest-rank percentile."""
    if not values:
        return None
    ordered = sorted(values)
    idx = max(0, math.ceil(pct / 100 * len(ordered)) - 1)
    return ordered[idx]


def is_negative(item: dict) -> bool:
    return item.get("type") == "negative" or not item.get("expected_ids")


def source_coverage(rows: list[dict], field: str) -> dict:
    """Compare sets of article IDs, counting each labelled question once.

    Additional articles are independent of coverage. A negative question has
    no expected sources, so it cannot be a hit (even vacuously).
    """
    counts = dict(n=0, full=0, partial=0, none=0, any=0, extra=0)
    for row in rows:
        if is_negative(row):
            continue
        required, found = set(row["expected_ids"]), set(row[field])
        counts["n"] += 1
        counts["extra"] += bool(found - required)
        counts["any"] += bool(required & found)
        counts["full" if required <= found else "partial" if required & found else "none"] += 1
    return counts


def answer_coverage(rows: list[dict]) -> dict:
    """Recompute from original rows, including mixed answers and old runs."""
    # The archive keeps raw citations for auditing. A reference removed by
    # check_answer must not improve the coverage of the displayed answer.
    checked = [dict(r, visible_ids=set(r["cited_ids"]) & set(r["retrieved_ids"])) for r in rows]
    positive = [r for r in checked if not is_negative(r)]
    multi = [r for r in positive if len(set(r["expected_ids"])) > 1]
    negative = [r for r in checked if is_negative(r)]

    def refusals(group: list[dict]) -> dict:
        marked = [r for r in group if r["no_answer"]]
        pure = sum(
            r.get("complete", True) and not r["cited_ids"]
            and " ".join(r["answer"].lower().split()).removesuffix(" это не юридическая консультация.")
            == "в базе нет ответа на этот вопрос."
            for r in marked
        )
        return {"n": len(group), "marker": len(marked), "pure": pure,
                "with_citations": sum(bool(r["visible_ids"]) for r in marked)}

    return {
        "citations": source_coverage(positive, "visible_ids"),
        "context": source_coverage(positive, "retrieved_ids"),
        "multi_citations": source_coverage(multi, "visible_ids"),
        "multi_context": source_coverage(multi, "retrieved_ids"),
        "positive_refusals": refusals(positive),
        "negative_refusals": refusals(negative),
    }


def coverage_text(counts: dict) -> str:
    return (f"из {counts['n']} вопросов все статьи найдены для {counts['full']}, "
            f"часть для {counts['partial']}, ни одной для {counts['none']}")


def coverage_labels(answers: dict) -> list[tuple[str, str]]:
    """Shared presentation for Markdown and /evals, also for archived JSON."""
    if "items" not in answers:
        return []
    coverage = answer_coverage(answers["items"])
    labels = []
    for key, label in (
        ("citations", "Ссылки после проверки"),
        ("context", "Статьи, переданные модели"),
        ("multi_citations", "Несколько источников, ссылки после проверки"),
        ("multi_context", "Несколько источников, статьи у модели"),
    ):
        c = coverage[key]
        if c["n"]:
            labels.append((label, coverage_text(c)))
    c = coverage["citations"]
    if c["n"]:
        labels.append(("Есть ссылки сверх разметки", f"{c['extra']} из {c['n']}"))
    for key, label in (("positive_refusals", "Вопросы с ответом в корпусе"),
                       ("negative_refusals", "Вопросы вне корпуса")):
        r = coverage[key]
        if r["n"]:
            labels.append((label, f"маркер отказа у {r['marker']} из {r['n']}, "
                           f"чистый отказ у {r['pure']}, маркер со ссылками у {r['with_citations']}"))
    return labels
