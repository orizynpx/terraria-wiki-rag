"""Offline Ragas evaluation using modern instructor-backed metrics."""

from __future__ import annotations

import asyncio
import csv
import json
import logging
import math
import re
import threading
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from pathlib import Path

from .config import JUDGE_MODEL

try:
    # Ragas validates metric LLMs with isinstance(..., InstructorBaseRagasLLM).
    from ragas.llms.base import InstructorBaseRagasLLM as _InstructorBaseRagasLLM
except ImportError:  # test/dev environments without the optional eval extras

    class _InstructorBaseRagasLLM:  # type: ignore[no-redef]
        pass


logger = logging.getLogger(__name__)

GEMINI_OPENAI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"

RAGAS_METRIC_NAMES = (
    "faithfulness",
    "context_precision",
    "context_recall",
    "factual_correctness",
)

# Supplementary metrics scored in a separate checkpoint/CSV so adding them
# never recomputes or overwrites the four-metric baseline.
RAGAS_EXTRA_METRIC_NAMES = ("answer_accuracy",)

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
_RATE_LIMIT_RE = re.compile(
    r"RESOURCE_EXHAUSTED|RATE_LIMIT|TOO_MANY_REQUESTS|"
    r"rate[ _-]?limit|quota exceeded|requests? per minute|requests? per day",
    re.IGNORECASE,
)
_DAILY_QUOTA_RE = re.compile(
    r"per[\s_-]?day|PerDay|\bRPD\b|requests? per day", re.IGNORECASE
)
_RETRY_DELAY_RE = re.compile(
    r"retryDelay'?\s*[:=]\s*'?(\d+(?:\.\d+)?)s", re.IGNORECASE
)
_RETRY_IN_RE = re.compile(r"retry in\s+(\d+(?:\.\d+)?)s", re.IGNORECASE)
_THOUGHT_BLOCK_RE = re.compile(r"<thought>(.*?)</thought>", re.DOTALL)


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


def _is_gemma4_model(model: str) -> bool:
    return "gemma-4" in model.lower()


def _strip_thought_text(text: str) -> str:
    """Remove Gemma 4 ``<thought>...</thought>`` blocks from response content."""
    if not text or "<thought>" not in text:
        return text
    cleaned = _THOUGHT_BLOCK_RE.sub("", text)
    while "<thought>" in cleaned:
        start = cleaned.index("<thought>")
        rest = cleaned[start + len("<thought>") :]
        end = rest.find("</thought>")
        if end != -1:
            cleaned = cleaned[:start] + rest[end + len("</thought>") :]
            continue
        # Truncated/unclosed thought block: keep the JSON that follows it.
        json_start = re.search(r"[\{\[]", rest)
        if json_start is not None:
            cleaned = cleaned[:start] + rest[json_start.start() :]
        else:
            cleaned = cleaned[:start]
    stripped = cleaned.strip()
    return stripped if stripped else text


def _strip_thought_payload(payload: object) -> bool:
    """Strip thought blocks in-place from an OpenAI chat completion payload."""
    if not isinstance(payload, dict):
        return False
    changed = False
    choices = payload.get("choices")
    if not isinstance(choices, list):
        return False
    for choice in choices:
        if not isinstance(choice, dict):
            continue
        message = choice.get("message")
        if not isinstance(message, dict):
            continue
        content = message.get("content")
        if isinstance(content, str):
            cleaned = _strip_thought_text(content)
            if cleaned != content:
                message["content"] = cleaned
                changed = True
    return changed


def _make_thought_stripping_http_client():
    """Return an httpx sync client that strips Gemma ``<thought>`` blocks."""
    try:
        import httpx
    except ImportError:
        return None

    class _ThoughtStrippingTransport(httpx.HTTPTransport):
        def handle_request(self, request):
            response = super().handle_request(request)
            content_type = response.headers.get("content-type", "").lower()
            if "json" not in content_type:
                return response
            try:
                raw = response.read()
                payload = json.loads(raw)
                if not _strip_thought_payload(payload):
                    return response
                body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
                headers = [
                    (name, value)
                    for name, value in response.headers.items()
                    if name.lower() not in {"content-length", "content-encoding"}
                ]
                return httpx.Response(
                    response.status_code,
                    headers=headers,
                    content=body,
                    request=request,
                )
            except Exception:  # noqa: BLE001 - fall back to the raw response
                return response

    return httpx.Client(transport=_ThoughtStrippingTransport())


def build_ragas_llm(api_key: str, model: str = JUDGE_MODEL):
    """Create a Ragas instructor LLM via Google AI Studio's OpenAI-compatible API.

    Ragas documents that its ``google-genai`` / instructor path can send invalid
    safety settings to Gemini. The OpenAI-compatible endpoint avoids that path,
    and client-side retries are disabled so our checkpointed retry loop owns
    backoff and error reporting.

    Gemma 4 models think by default; their ``<thought>`` blocks break
    Instructor's JSON parsing. Thinking is disabled via ``reasoning_effort``
    (``minimal`` is Gemma 4's off level) and any residual thought block is
    stripped from response content before parsing.
    """
    from openai import OpenAI
    from ragas.llms import llm_factory

    client_kwargs: dict[str, object] = {
        "api_key": api_key,
        "base_url": GEMINI_OPENAI_BASE_URL,
        "max_retries": 0,
        "timeout": 120.0,
    }
    factory_kwargs: dict[str, object] = {"max_tokens": 2048}
    if _is_gemma4_model(model):
        factory_kwargs["extra_body"] = {"reasoning_effort": "minimal"}
        http_client = _make_thought_stripping_http_client()
        if http_client is not None:
            client_kwargs["http_client"] = http_client

    client = OpenAI(**client_kwargs)
    return llm_factory(model, provider="openai", client=client, **factory_kwargs)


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


def build_ragas_extra_metrics(llm) -> dict:
    """Instantiate supplementary LLM-only metrics scored separately."""
    from ragas.metrics.collections import AnswerAccuracy

    return {
        "answer_accuracy": AnswerAccuracy(llm=llm),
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
    if name == "answer_accuracy":
        return await metric.ascore(
            user_input=row["question"],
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


def _is_rate_limit_error(exc: Exception) -> bool:
    codes = _exception_status_codes(exc)
    if codes:
        return 429 in codes
    message = "\n".join(str(item) for item in _iter_exception_chain(exc))
    return bool(_RATE_LIMIT_RE.search(message))


def _is_daily_quota_error(exc: Exception) -> bool:
    message = "\n".join(str(item) for item in _iter_exception_chain(exc))
    return bool(_DAILY_QUOTA_RE.search(message))


def _retry_delay_seconds(exc: Exception) -> float | None:
    message = "\n".join(str(item) for item in _iter_exception_chain(exc))
    match = _RETRY_DELAY_RE.search(message) or _RETRY_IN_RE.search(message)
    if match is None:
        return None
    return max(0.0, float(match.group(1)))


class _KeyPoolLLM(_InstructorBaseRagasLLM):
    """Rotate across per-project Ragas LLMs when a key hits a rate limit.

    429 quota errors are scoped per project, so moving to the next key restores
    capacity. Other failures (notably model-wide 503 high-demand errors) are
    raised immediately for the outer retry loop to handle with backoff.
    """

    def __init__(
        self,
        llms: Sequence[object],
        *,
        default_cooldown_seconds: float = 60.0,
    ) -> None:
        if not llms:
            raise ValueError("at least one LLM is required")
        self._llms = list(llms)
        self._cooldown_until = [0.0] * len(self._llms)
        self._cursor = 0
        self._default_cooldown_seconds = default_cooldown_seconds

    def _cool_down(self, index: int, exc: Exception) -> None:
        delay = (
            float("inf")
            if _is_daily_quota_error(exc)
            else (_retry_delay_seconds(exc) or self._default_cooldown_seconds)
        )
        self._cooldown_until[index] = time.monotonic() + delay
        self._cursor = (index + 1) % len(self._llms)

    def generate(self, prompt: str, response_model):
        return _run_coroutine(self.agenerate(prompt, response_model))

    async def agenerate(self, prompt: str, response_model):
        count = len(self._llms)
        start = self._cursor
        order = [(start + offset) % count for offset in range(count)]
        now = time.monotonic()
        ready = [index for index in order if self._cooldown_until[index] <= now]
        cooling = sorted(
            (index for index in order if self._cooldown_until[index] > now),
            key=lambda index: self._cooldown_until[index],
        )
        last_error: Exception | None = None
        for index in ready + cooling:
            try:
                result = await self._llms[index].agenerate(prompt, response_model)  # type: ignore[attr-defined]
            except Exception as exc:  # noqa: BLE001 - re-raised below when final
                if not _is_rate_limit_error(exc):
                    raise
                last_error = exc
                self._cool_down(index, exc)
                continue
            self._cursor = index
            self._cooldown_until[index] = 0.0
            return result
        assert last_error is not None
        raise last_error


def _collect_api_keys(
    *,
    api_key: str | Sequence[str] | None = None,
    api_keys: Sequence[str] | None = None,
) -> list[str]:
    raw: list[str] = []
    if api_keys is not None:
        raw.extend(api_keys)
    if api_key is not None:
        if isinstance(api_key, str):
            raw.append(api_key)
        else:
            raw.extend(api_key)
    keys: list[str] = []
    seen: set[str] = set()
    for value in raw:
        key = str(value).strip() if value is not None else ""
        if key and key not in seen:
            seen.add(key)
            keys.append(key)
    return keys


def _row_matches_model(
    row: Mapping | None,
    model: str,
    *,
    metric_names: Sequence[str] = RAGAS_METRIC_NAMES,
) -> bool:
    """True when a complete checkpoint row was scored by ``model``.

    Untagged rows are never reused because their judge model is unknown.
    """
    if not row_is_complete(row, metric_names=metric_names):
        return False
    return row.get("judge_model") == model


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


def row_is_complete(
    row: Mapping | None,
    *,
    metric_names: Sequence[str] = RAGAS_METRIC_NAMES,
) -> bool:
    """True when a checkpoint row has finite scores for every required metric."""
    if not row:
        return False
    for name in metric_names:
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


def _run_ragas_metric_set(
    eval_results: Sequence[Mapping],
    *,
    metric_names: Sequence[str],
    build_metrics: Callable[[object], dict],
    metric_set: str | None = None,
    api_key: str | Sequence[str] | None = None,
    api_keys: Sequence[str] | None = None,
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
    rows = build_ragas_input_rows(eval_results, answerable_only=answerable_only)
    if not rows:
        return []
    existing = {}
    if checkpoint_path is not None and resume:
        existing = load_scored_rows(checkpoint_path)
    pending = [
        row
        for row in rows
        if not _row_matches_model(
            existing.get(row["id"]), model, metric_names=metric_names
        )
    ]
    if not pending:
        return [existing[row["id"]] for row in rows]

    keys = _collect_api_keys(api_key=api_key, api_keys=api_keys)
    if not keys:
        raise ValueError("at least one API key is required to score Ragas rows")

    # Instructor logs each API failure as a raw ERROR before wrapping it; we
    # report retries/failures with the wrapped cause and status ourselves.
    logging.getLogger("instructor").setLevel(logging.CRITICAL)

    llms = [build_ragas_llm(key, model=model) for key in keys]
    llm = _KeyPoolLLM(llms) if len(llms) > 1 else llms[0]
    metrics = build_metrics(llm)

    def _on_row(scored: dict) -> None:
        scored["judge_model"] = model
        if metric_set is not None:
            scored["metric_set"] = metric_set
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


def run_ragas_evaluation(
    eval_results: Sequence[Mapping],
    *,
    api_key: str | Sequence[str] | None = None,
    api_keys: Sequence[str] | None = None,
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
    """Run Ragas metrics with per-row checkpoint/resume and judge tagging.

    Multiple API keys from separate Google Cloud projects can be supplied via
    ``api_keys``; the evaluator rotates to another key on 429 quota errors.
    Checkpoint rows scored by a different ``model`` are not reused, so a run
    never mixes scores from different judges.
    """
    return _run_ragas_metric_set(
        eval_results,
        metric_names=RAGAS_METRIC_NAMES,
        build_metrics=build_ragas_metrics,
        api_key=api_key,
        api_keys=api_keys,
        model=model,
        answerable_only=answerable_only,
        concurrency=concurrency,
        min_interval_seconds=min_interval_seconds,
        max_retries=max_retries,
        retry_delay_seconds=retry_delay_seconds,
        raise_exceptions=raise_exceptions,
        checkpoint_path=checkpoint_path,
        resume=resume,
        checkpoint_callback=checkpoint_callback,
    )


def run_ragas_extra_evaluation(
    eval_results: Sequence[Mapping],
    *,
    api_key: str | Sequence[str] | None = None,
    api_keys: Sequence[str] | None = None,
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
    """Score supplementary Ragas metrics without touching baseline results.

    Uses its own checkpoint (expected at ``RAGAS_EXTRA_ROWS_FILENAME``), tags
    rows with ``judge_model`` and ``metric_set``, and only checks completeness
    for the supplementary metric names. Existing baseline files are never read
    or written here.
    """
    return _run_ragas_metric_set(
        eval_results,
        metric_names=RAGAS_EXTRA_METRIC_NAMES,
        build_metrics=build_ragas_extra_metrics,
        metric_set=",".join(RAGAS_EXTRA_METRIC_NAMES),
        api_key=api_key,
        api_keys=api_keys,
        model=model,
        answerable_only=answerable_only,
        concurrency=concurrency,
        min_interval_seconds=min_interval_seconds,
        max_retries=max_retries,
        retry_delay_seconds=retry_delay_seconds,
        raise_exceptions=raise_exceptions,
        checkpoint_path=checkpoint_path,
        resume=resume,
        checkpoint_callback=checkpoint_callback,
    )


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
