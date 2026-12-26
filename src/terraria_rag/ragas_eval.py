"""Offline Ragas evaluation using modern instructor-backed metrics."""

from __future__ import annotations

import asyncio
import csv
import json
import logging
import math
import re
import threading
from collections.abc import Callable, Iterator, Mapping, Sequence
from pathlib import Path

from .config import JUDGE_MODEL

logger = logging.getLogger(__name__)

GEMINI_OPENAI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"

RAGAS_METRIC_NAMES = (
    "faithfulness",
    "context_precision",
    "context_recall",
    "factual_correctness",
)

_RETRYABLE_STATUS_CODES = frozenset({408, 409, 425, 429, 500, 502, 503, 504})
_RETRYABLE_EXCEPTION_NAMES = frozenset(
    {
        "ServerError",
        "InternalServerError",
        "ServiceUnavailableError",
        "RateLimitError",
        "APITimeoutError",
        "APIConnectionError",
        "TimeoutError",
        "ConnectionError",
    }
)
_RETRYABLE_STATUS_RE = re.compile(r"\b(?:408|409|425|429|500|502|503|504)\b")
_RETRYABLE_TOKEN_RE = re.compile(
    r"RESOURCE_EXHAUSTED|RATE_LIMIT|TOO_MANY_REQUESTS|SERVICE_UNAVAILABLE|"
    r"DEADLINE_EXCEEDED|INTERNAL_SERVER_ERROR|SERVER_ERROR|OVERLOADED"
)
_RETRYABLE_PHRASE_RE = re.compile(
    r"rate[ _-]?limit|too many requests|"
    r"service (?:is )?(?:temporarily )?unavailable|temporarily unavailable|"
    r"internal server error|timed? ?out|timeout|"
    r"connection (?:reset|error|refused)|overloaded",
    re.IGNORECASE,
)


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
    """Create a Ragas instructor LLM via Google AI Studio's OpenAI-compatible API.

    Ragas documents that its ``google-genai`` / instructor path can send invalid
    safety settings to Gemini. The OpenAI-compatible endpoint avoids that path,
    and client-side retries are disabled so our checkpointed retry loop owns
    backoff and error reporting.
    """
    from openai import OpenAI
    from ragas.llms import llm_factory

    client = OpenAI(
        api_key=api_key,
        base_url=GEMINI_OPENAI_BASE_URL,
        max_retries=0,
        timeout=120.0,
    )
    return llm_factory(model, provider="openai", client=client, max_tokens=2048)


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


def _iter_exception_chain(exc: BaseException) -> Iterator[BaseException]:
    """Yield an exception and its wrapped causes without cycling."""
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        yield current
        current = getattr(current, "__cause__", None) or getattr(
            current, "__context__", None
        )


def _exception_status_codes(exc: BaseException) -> list[int]:
    codes: list[int] = []
    for item in _iter_exception_chain(exc):
        for attr in ("status_code", "code", "status"):
            value = getattr(item, attr, None)
            if isinstance(value, bool):
                continue
            if isinstance(value, int):
                codes.append(value)
            elif isinstance(value, str) and value.strip().isdigit():
                codes.append(int(value.strip()))
        response = getattr(item, "response", None)
        status = getattr(response, "status_code", None)
        if isinstance(status, int) and not isinstance(status, bool):
            codes.append(status)
    return codes


def _is_retryable_error(exc: Exception) -> bool:
    codes = _exception_status_codes(exc)
    if any(code in _RETRYABLE_STATUS_CODES for code in codes):
        return True
    if codes:
        # The API returned an explicit non-retryable HTTP status (e.g. 400/401/403).
        return False
    if isinstance(exc, (TimeoutError, ConnectionError)):
        return True
    chain = list(_iter_exception_chain(exc))
    if any(type(item).__name__ in _RETRYABLE_EXCEPTION_NAMES for item in chain):
        return True
    message = "\n".join(f"{type(item).__name__}: {item}" for item in chain)
    return bool(
        _RETRYABLE_STATUS_RE.search(message)
        or _RETRYABLE_TOKEN_RE.search(message)
        or _RETRYABLE_PHRASE_RE.search(message)
    )


def _format_error(exc: BaseException, *, max_chars: int = 2000) -> str:
    """Render an exception plus wrapped causes for checkpoints and logs."""
    parts: list[str] = []
    for item in _iter_exception_chain(exc):
        detail = str(item).strip()
        label = (
            f"{type(item).__name__}: {detail}" if detail else type(item).__name__
        )
        if label not in parts:
            parts.append(label)
    text = " | caused by: ".join(parts)
    if len(text) > max_chars:
        return text[: max_chars - 3] + "..."
    return text


def load_scored_rows(path: str | Path) -> dict[str, dict]:
    """Read completed row records from a JSONL checkpoint (last wins)."""
    checkpoint = Path(path)
    rows: dict[str, dict] = {}
    if not checkpoint.exists():
        return rows
    with checkpoint.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(row, dict) and row.get("id"):
                rows[str(row["id"])] = row
    return rows


def append_scored_row(path: str | Path, row: Mapping) -> None:
    """Append one scored row to a JSONL checkpoint."""
    checkpoint = Path(path)
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    with checkpoint.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(dict(row), ensure_ascii=False) + "\n")
        handle.flush()


def row_is_complete(row: Mapping | None) -> bool:
    """True when a checkpoint row has finite scores for every required metric."""
    if not row:
        return False
    for name in RAGAS_METRIC_NAMES:
        value = row.get(name)
        if not isinstance(value, (int, float)) or not math.isfinite(float(value)):
            return False
    return True


async def score_ragas_rows_async(
    rows: Sequence[Mapping],
    metrics: Mapping,
    *,
    concurrency: int = 1,
    min_interval_seconds: float = 0.0,
    max_retries: int = 3,
    retry_delay_seconds: float = 30.0,
    raise_exceptions: bool = False,
    on_row_scored: Callable[[dict], None] | None = None,
) -> list[dict]:
    """Score rows with the supplied metric objects, throttling and retrying."""
    semaphore = asyncio.Semaphore(max(1, concurrency))
    interval_lock = asyncio.Lock()
    last_call_started = 0.0

    async def throttle() -> None:
        nonlocal last_call_started
        if min_interval_seconds <= 0:
            return
        async with interval_lock:
            loop = asyncio.get_running_loop()
            wait = last_call_started + min_interval_seconds - loop.time()
            if wait > 0:
                await asyncio.sleep(wait)
            last_call_started = loop.time()

    async def score_row(row: Mapping) -> dict:
        scored = {
            "id": row.get("id", ""),
            "question": row.get("question", ""),
        }
        for name, metric in metrics.items():
            async with semaphore:
                for attempt in range(max_retries + 1):
                    try:
                        await throttle()
                        result = await _score_metric(name, metric, row)
                        value = float(result.value)
                        scored[name] = value if not math.isnan(value) else float("nan")
                        break
                    except Exception as exc:
                        retryable = _is_retryable_error(exc)
                        if retryable and attempt < max_retries:
                            delay = retry_delay_seconds * (attempt + 1)
                            logger.warning(
                                "Retrying Ragas metric %s for row %s "
                                "(attempt %d/%d, sleeping %.0fs): %s",
                                name,
                                scored["id"],
                                attempt + 1,
                                max_retries + 1,
                                delay,
                                _format_error(exc),
                            )
                            await asyncio.sleep(delay)
                            continue
                        if raise_exceptions:
                            raise
                        scored[name] = float("nan")
                        scored[f"{name}_error"] = _format_error(exc)
                        logger.warning(
                            "Ragas metric %s failed for row %s: %s",
                            name,
                            scored["id"],
                            scored[f"{name}_error"],
                        )
                        break
        if on_row_scored is not None:
            on_row_scored(scored)
        return scored

    return list(await asyncio.gather(*(score_row(row) for row in rows)))


def run_ragas_evaluation(
    eval_results: Sequence[Mapping],
    *,
    api_key: str,
    model: str = JUDGE_MODEL,
    answerable_only: bool = True,
    concurrency: int = 1,
    min_interval_seconds: float = 5.0,
    max_retries: int = 3,
    retry_delay_seconds: float = 30.0,
    raise_exceptions: bool = False,
    checkpoint_path: str | Path | None = None,
    resume: bool = True,
    checkpoint_callback: Callable[[dict], None] | None = None,
) -> list[dict]:
    """Run Ragas metrics with optional per-row JSONL checkpoint/resume."""
    rows = build_ragas_input_rows(eval_results, answerable_only=answerable_only)
    if not rows:
        return []
    existing = {}
    if checkpoint_path is not None and resume:
        existing = load_scored_rows(checkpoint_path)
    pending = [row for row in rows if not row_is_complete(existing.get(row["id"]))]
    if not pending:
        return [existing[row["id"]] for row in rows]

    # Instructor logs each API failure as a raw ERROR before wrapping it; we
    # report retries/failures with the wrapped cause and status ourselves.
    logging.getLogger("instructor").setLevel(logging.CRITICAL)

    llm = build_ragas_llm(api_key, model=model)
    metrics = build_ragas_metrics(llm)

    def _on_row(scored: dict) -> None:
        if checkpoint_path is not None:
            append_scored_row(checkpoint_path, scored)
        existing[scored["id"]] = scored
        if checkpoint_callback is not None:
            checkpoint_callback(scored)

    scored_rows = _run_coroutine(
        score_ragas_rows_async(
            pending,
            metrics,
            concurrency=concurrency,
            min_interval_seconds=min_interval_seconds,
            max_retries=max_retries,
            retry_delay_seconds=retry_delay_seconds,
            raise_exceptions=raise_exceptions,
            on_row_scored=_on_row,
        )
    )
    for row in scored_rows:
        existing[row["id"]] = row
    return [existing[row["id"]] for row in rows if row["id"] in existing]


def _run_coroutine(coroutine):
    """Run a coroutine without globally patching asyncio.

    ``nest_asyncio.apply()`` breaks uvicorn on Python 3.13 because uvicorn
    passes ``loop_factory`` to ``asyncio.run``. If the caller already has a
    running loop (e.g. some notebook kernels), run the coroutine in a fresh
    loop on a short-lived worker thread instead.
    """
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coroutine)

    outcome: dict[str, object] = {}

    def _worker() -> None:
        try:
            outcome["value"] = asyncio.run(coroutine)
        except BaseException as exc:  # noqa: BLE001 - re-raised on caller thread
            outcome["error"] = exc

    worker = threading.Thread(target=_worker, name="ragas-eval")
    worker.start()
    worker.join()
    if "error" in outcome:
        raise outcome["error"]  # type: ignore[misc]
    return outcome.get("value")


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
