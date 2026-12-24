"""Offline Ragas evaluation using modern instructor-backed metrics."""

from __future__ import annotations

import asyncio
import csv
import math
from collections.abc import Mapping, Sequence
from pathlib import Path

from .config import JUDGE_MODEL


def build_ragas_input_rows(
    eval_results: Sequence[Mapping],
    *,
    answerable_only: bool = True,
) -> list[dict]:
    """Convert inference result dicts into metric input rows."""
    rows: list[dict] = []
    for result in eval_results:
        if answerable_only and not result.get("answerable", False):
            continue
        rows.append(
            {
                "id": str(result.get("id", "")),
                "question": str(result.get("question", "")),
                "answer": str(result.get("answer", "")),
                "ground_truth": str(result.get("ground_truth", "")),
                "contexts": [str(context) for context in result.get("contexts", [])],
            }
        )
    return rows


def build_ragas_llm(api_key: str, model: str = JUDGE_MODEL):
    """Create a Ragas instructor LLM backed by google-genai Gemini."""
    from google import genai
    from ragas.llms import llm_factory

    client = genai.Client(api_key=api_key)
    return llm_factory(model, provider="google", client=client, max_tokens=2048)


def build_ragas_metrics(llm) -> dict:
    """Instantiate the four LLM-only metrics used for offline scoring."""
    from ragas.metrics.collections import (
        ContextPrecisionWithReference,
        ContextRecall,
        FactualCorrectness,
        Faithfulness,
    )

    return {
        "faithfulness": Faithfulness(llm=llm),
        "context_precision": ContextPrecisionWithReference(llm=llm),
        "context_recall": ContextRecall(llm=llm),
        "factual_correctness": FactualCorrectness(llm=llm, mode="f1"),
    }


async def _score_metric(name: str, metric, row: Mapping):
    if name == "faithfulness":
        return await metric.ascore(
            user_input=row["question"],
            response=row["answer"],
            retrieved_contexts=row["contexts"],
        )
    if name == "context_precision":
        return await metric.ascore(
            user_input=row["question"],
            reference=row["ground_truth"],
            retrieved_contexts=row["contexts"],
        )
    if name == "context_recall":
        return await metric.ascore(
            user_input=row["question"],
            retrieved_contexts=row["contexts"],
            reference=row["ground_truth"],
        )
    if name == "factual_correctness":
        return await metric.ascore(
            response=row["answer"],
            reference=row["ground_truth"],
        )
    raise ValueError(f"unknown Ragas metric name: {name}")


async def score_ragas_rows_async(
    rows: Sequence[Mapping],
    metrics: Mapping,
    *,
    concurrency: int = 2,
    raise_exceptions: bool = False,
) -> list[dict]:
    """Score rows with the supplied metric objects."""
    semaphore = asyncio.Semaphore(max(1, concurrency))

    async def score_row(row: Mapping) -> dict:
        scored = {
            "id": row.get("id", ""),
            "question": row.get("question", ""),
        }
        for name, metric in metrics.items():
            async with semaphore:
                try:
                    result = await _score_metric(name, metric, row)
                    value = float(result.value)
                    scored[name] = value if not math.isnan(value) else float("nan")
                except Exception as exc:
                    if raise_exceptions:
                        raise
                    scored[name] = float("nan")
                    scored[f"{name}_error"] = f"{type(exc).__name__}: {exc}"
        return scored

    return list(await asyncio.gather(*(score_row(row) for row in rows)))


def run_ragas_evaluation(
    eval_results: Sequence[Mapping],
    *,
    api_key: str,
    model: str = JUDGE_MODEL,
    answerable_only: bool = True,
    concurrency: int = 2,
    raise_exceptions: bool = False,
) -> list[dict]:
    """Run the Ragas metrics on inference results in a fresh event loop."""
    rows = build_ragas_input_rows(eval_results, answerable_only=answerable_only)
    if not rows:
        return []
    llm = build_ragas_llm(api_key, model=model)
    metrics = build_ragas_metrics(llm)
    try:
        import nest_asyncio

        nest_asyncio.apply()
    except ImportError:
        pass
    return asyncio.run(
        score_ragas_rows_async(
            rows,
            metrics,
            concurrency=concurrency,
            raise_exceptions=raise_exceptions,
        )
    )


def write_ragas_csv(path: str | Path, rows: Sequence[Mapping]) -> Path:
    """Write Ragas score rows to a CSV file."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        destination.write_text("", encoding="utf-8")
        return destination
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with destination.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return destination
