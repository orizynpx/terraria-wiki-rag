import asyncio
import json
import sys
import types
from types import SimpleNamespace

import pytest

from terraria_rag import ragas_eval
from terraria_rag.ragas_eval import (
    build_ragas_input_rows,
    row_is_complete,
    run_ragas_evaluation,
    run_ragas_extra_evaluation,
    score_ragas_rows_async,
    write_ragas_csv,
)


class FakeMetric:
    def __init__(self, value=0.75):
        self.value = value
        self.calls = []

    async def ascore(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(value=self.value)


class FailingMetric:
    async def ascore(self, **kwargs):
        raise RuntimeError("judge unavailable")


class StatusError(Exception):
    def __init__(self, message, *, status_code=None, code=None):
        super().__init__(message)
        if status_code is not None:
            self.status_code = status_code
        if code is not None:
            self.code = code


class FlakyMetric:
    def __init__(self):
        self.calls = 0

    async def ascore(self, **kwargs):
        self.calls += 1
        if self.calls == 1:
            raise StatusError("503 UNAVAILABLE", status_code=503)
        return SimpleNamespace(value=0.8)


class BadRequestMetric:
    def __init__(self):
        self.calls = 0

    async def ascore(self, **kwargs):
        self.calls += 1
        raise StatusError("400 INVALID_ARGUMENT", status_code=400)


def test_build_ragas_input_rows_filters_unanswerable():
    results = [
        {
            "id": "q01",
            "question": "Q1",
            "answer": "A1",
            "ground_truth": "G1",
            "answerable": True,
            "contexts": ["[Source 1] X"],
        },
        {
            "id": "q24",
            "question": "Q2",
            "answer": "A2",
            "ground_truth": "G2",
            "answerable": False,
            "contexts": [],
        },
    ]
    rows = build_ragas_input_rows(results)
    assert [row["id"] for row in rows] == ["q01"]
    assert rows[0]["contexts"] == ["[Source 1] X"]


def test_score_ragas_rows_calls_metrics_and_records_errors():
    rows = [
        {
            "id": "q01",
            "question": "Q1",
            "answer": "A1",
            "ground_truth": "G1",
            "contexts": ["C1"],
        }
    ]
    metrics = {
        "faithfulness": FakeMetric(0.9),
        "context_recall": FakeMetric(0.5),
        "factual_correctness": FailingMetric(),
    }
    scored = asyncio.run(score_ragas_rows_async(rows, metrics, concurrency=1))
    assert scored[0]["faithfulness"] == 0.9
    assert scored[0]["context_recall"] == 0.5
    assert scored[0]["factual_correctness"] != scored[0]["factual_correctness"]  # NaN
    assert "factual_correctness_error" in scored[0]
    assert metrics["faithfulness"].calls[0]["user_input"] == "Q1"


def test_row_is_complete_requires_all_finite_metrics():
    complete = {
        "id": "q01",
        "faithfulness": 1.0,
        "context_precision": 0.8,
        "context_recall": 1.0,
        "factual_correctness": 0.5,
    }
    assert row_is_complete(complete)
    assert not row_is_complete(dict(complete, factual_correctness=float("nan")))
    assert not row_is_complete({"id": "q01", "faithfulness": 1.0})
    extra_only = {"id": "q01", "answer_accuracy": 1.0}
    assert not row_is_complete(extra_only)
    assert row_is_complete(
        extra_only, metric_names=ragas_eval.RAGAS_EXTRA_METRIC_NAMES
    )
    assert not row_is_complete(
        {"id": "q01", "answer_accuracy": float("nan")},
        metric_names=ragas_eval.RAGAS_EXTRA_METRIC_NAMES,
    )


def test_score_ragas_rows_routes_answer_accuracy_inputs():
    rows = [
        {
            "id": "q01",
            "question": "Q1",
            "answer": "A1",
            "ground_truth": "G1",
            "contexts": ["C1"],
        }
    ]
    metric = FakeMetric(0.75)
    scored = asyncio.run(
        score_ragas_rows_async(rows, {"answer_accuracy": metric}, concurrency=1)
    )
    assert scored[0]["answer_accuracy"] == 0.75
    assert metric.calls == [
        {"user_input": "Q1", "response": "A1", "reference": "G1"}
    ]


class PooledLLM:
    def __init__(self, outcomes):
        self.outcomes = list(outcomes)
        self.calls = 0

    async def agenerate(self, prompt, response_model):
        self.calls += 1
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


def test_key_pool_rotates_on_rate_limit_and_honors_retry_delay():
    first = PooledLLM(
        [
            StatusError("429 RESOURCE_EXHAUSTED retryDelay': '42s'", status_code=429),
            "should-not-be-used",
        ]
    )
    second = PooledLLM(["ok", "ok2"])
    pool = ragas_eval._KeyPoolLLM([first, second])

    assert asyncio.run(pool.agenerate("prompt", object)) == "ok"
    assert asyncio.run(pool.agenerate("prompt", object)) == "ok2"
    assert first.calls == 1
    assert second.calls == 2


def test_key_pool_disables_daily_exhausted_key_for_rest_of_run():
    first = PooledLLM(
        [
            StatusError("Quota exceeded: requests per day limit", status_code=429),
            "should-not-be-used",
        ]
    )
    second = PooledLLM(["ok", "ok2"])
    pool = ragas_eval._KeyPoolLLM([first, second])

    assert asyncio.run(pool.agenerate("prompt", object)) == "ok"
    assert asyncio.run(pool.agenerate("prompt", object)) == "ok2"
    assert first.calls == 1


def test_key_pool_does_not_rotate_on_503():
    first = PooledLLM([StatusError("503 UNAVAILABLE", status_code=503)])
    second = PooledLLM(["ok"] * 3)
    pool = ragas_eval._KeyPoolLLM([first, second])

    with pytest.raises(StatusError):
        asyncio.run(pool.agenerate("prompt", object))
    assert second.calls == 0


def test_strip_thought_text_and_payload():
    stripped = ragas_eval._strip_thought_text(
        '<thought>reasoning</thought>\n{"statements": []}'
    )
    assert stripped == '{"statements": []}'
    assert (
        ragas_eval._strip_thought_text('<thought>reasoning without braces\n{"a": 2}')
        == '{"a": 2}'
    )
    assert ragas_eval._strip_thought_text('{"a": 1}') == '{"a": 1}'

    payload = {
        "choices": [
            {"message": {"content": '<thought>plan</thought>\n{"a": 1}'}},
            {"message": {"content": '{"b": 2}'}},
        ]
    }
    assert ragas_eval._strip_thought_payload(payload)
    assert payload["choices"][0]["message"]["content"] == '{"a": 1}'
    assert payload["choices"][1]["message"]["content"] == '{"b": 2}'


@pytest.mark.parametrize("old_judge_model", ["gemini-3.5-flash-lite", None])
def test_run_ragas_evaluation_does_not_mix_judge_models(
    tmp_path, monkeypatch, old_judge_model
):
    checkpoint = tmp_path / "ragas_rows.jsonl"
    old_row = {
        "id": "q01",
        "question": "Q1",
        "faithfulness": 1.0,
        "context_precision": 0.9,
        "context_recall": 1.0,
        "factual_correctness": 0.7,
    }
    if old_judge_model is not None:
        old_row["judge_model"] = old_judge_model
    checkpoint.write_text(json.dumps(old_row) + "\n", encoding="utf-8")
    eval_results = [
        {
            "id": "q01",
            "question": "Q1",
            "answer": "A",
            "ground_truth": "G",
            "answerable": True,
            "contexts": ["C"],
        }
    ]
    built = []
    monkeypatch.setattr(
        ragas_eval,
        "build_ragas_llm",
        lambda api_key, model: built.append((api_key, model)) or object(),
    )
    seen_llms = []

    def fake_metrics(llm):
        seen_llms.append(llm)
        return {name: FakeMetric(0.8) for name in ragas_eval.RAGAS_METRIC_NAMES}

    monkeypatch.setattr(ragas_eval, "build_ragas_metrics", fake_metrics)

    result = run_ragas_evaluation(
        eval_results,
        api_keys=["key-a", "key-b"],
        model="gemma-4-26b-a4b-it",
        checkpoint_path=checkpoint,
    )
    assert built == [
        ("key-a", "gemma-4-26b-a4b-it"),
        ("key-b", "gemma-4-26b-a4b-it"),
    ]
    assert isinstance(seen_llms[0], ragas_eval._KeyPoolLLM)
    assert result[0]["judge_model"] == "gemma-4-26b-a4b-it"
    assert result[0]["faithfulness"] == 0.8


def test_run_ragas_evaluation_resumes_completed_checkpoint_rows(tmp_path, monkeypatch):
    checkpoint = tmp_path / "ragas_rows.jsonl"
    judge_model = ragas_eval.JUDGE_MODEL
    completed = {
        "id": "q01",
        "question": "Q1",
        "judge_model": judge_model,
        "faithfulness": 1.0,
        "context_precision": 0.9,
        "context_recall": 1.0,
        "factual_correctness": 0.7,
    }
    failed = {
        "id": "q02",
        "question": "Q2",
        "judge_model": judge_model,
        "faithfulness": float("nan"),
        "context_precision": 0.5,
        "context_recall": 0.5,
        "factual_correctness": 0.5,
    }
    checkpoint.write_text(
        json.dumps(completed) + "\n" + json.dumps(failed) + "\n",
        encoding="utf-8",
    )
    eval_results = [
        {
            "id": row["id"],
            "question": row["question"],
            "answer": "A",
            "ground_truth": "G",
            "answerable": True,
            "contexts": ["C"],
        }
        for row in (completed, failed)
    ]
    monkeypatch.setattr(ragas_eval, "build_ragas_llm", lambda api_key, model: object())
    monkeypatch.setattr(
        ragas_eval,
        "build_ragas_metrics",
        lambda llm: {
            name: FakeMetric(0.8) for name in ragas_eval.RAGAS_METRIC_NAMES
        },
    )
    synced = []
    result = run_ragas_evaluation(
        eval_results,
        api_key="unused",
        checkpoint_path=checkpoint,
        checkpoint_callback=lambda row: synced.append(row["id"]),
    )
    assert [row["id"] for row in result] == ["q01", "q02"]
    assert result[0]["faithfulness"] == 1.0  # reused, not rescored
    assert result[1]["faithfulness"] == 0.8  # failed row retried
    assert all(result[1][name] == 0.8 for name in ragas_eval.RAGAS_METRIC_NAMES)
    assert synced == ["q02"]

    # A second run sees all rows complete and makes no metric calls.
    called = []
    monkeypatch.setattr(
        ragas_eval,
        "build_ragas_metrics",
        lambda llm: (_ for _ in ()).throw(AssertionError("should not rebuild metrics")),
    )
    result2 = run_ragas_evaluation(
        eval_results,
        api_key="unused",
        checkpoint_path=checkpoint,
        checkpoint_callback=lambda row: called.append(row["id"]),
    )
    assert [row["id"] for row in result2] == ["q01", "q02"]
    assert called == []


def test_run_ragas_extra_evaluation_is_separate_and_resumable(tmp_path, monkeypatch):
    checkpoint = tmp_path / "ragas_extra_rows.jsonl"
    judge_model = ragas_eval.JUDGE_MODEL
    completed_extra = {
        "id": "q01",
        "question": "Q1",
        "answer_accuracy": 1.0,
        "judge_model": judge_model,
        "metric_set": "answer_accuracy",
    }
    baseline_only = {
        "id": "q02",
        "question": "Q2",
        "judge_model": judge_model,
        "faithfulness": 1.0,
        "context_precision": 0.9,
        "context_recall": 1.0,
        "factual_correctness": 0.7,
    }
    checkpoint.write_text(
        json.dumps(completed_extra) + "\n" + json.dumps(baseline_only) + "\n",
        encoding="utf-8",
    )
    baseline_checkpoint = tmp_path / "ragas_rows.jsonl"
    baseline_text = json.dumps(baseline_only) + "\n"
    baseline_checkpoint.write_text(baseline_text, encoding="utf-8")
    eval_results = [
        {
            "id": row["id"],
            "question": row["question"],
            "answer": "A",
            "ground_truth": "G",
            "answerable": True,
            "contexts": ["C"],
        }
        for row in (completed_extra, baseline_only)
    ]
    monkeypatch.setattr(ragas_eval, "build_ragas_llm", lambda api_key, model: object())
    monkeypatch.setattr(
        ragas_eval,
        "build_ragas_extra_metrics",
        lambda llm: {"answer_accuracy": FakeMetric(0.75)},
    )
    synced = []
    result = run_ragas_extra_evaluation(
        eval_results,
        api_key="unused",
        checkpoint_path=checkpoint,
        checkpoint_callback=lambda row: synced.append(row["id"]),
    )
    assert [row["id"] for row in result] == ["q01", "q02"]
    assert result[0]["answer_accuracy"] == 1.0  # reused, not rescored
    assert result[1]["answer_accuracy"] == 0.75  # baseline row is not complete
    assert result[1]["judge_model"] == judge_model
    assert result[1]["metric_set"] == "answer_accuracy"
    assert "faithfulness" not in result[1]
    assert synced == ["q02"]
    assert baseline_checkpoint.read_text(encoding="utf-8") == baseline_text

    monkeypatch.setattr(
        ragas_eval,
        "build_ragas_extra_metrics",
        lambda llm: (_ for _ in ()).throw(AssertionError("should not rebuild metrics")),
    )
    called = []
    result2 = run_ragas_extra_evaluation(
        eval_results,
        api_key="unused",
        checkpoint_path=checkpoint,
        checkpoint_callback=lambda row: called.append(row["id"]),
    )
    assert [row["id"] for row in result2] == ["q01", "q02"]
    assert called == []


@pytest.mark.parametrize("old_judge_model", ["gemini-3.5-flash-lite", None])
def test_run_ragas_extra_evaluation_does_not_mix_judge_models(
    tmp_path, monkeypatch, old_judge_model
):
    checkpoint = tmp_path / "ragas_extra_rows.jsonl"
    old_row = {
        "id": "q01",
        "question": "Q1",
        "answer_accuracy": 1.0,
        "metric_set": "answer_accuracy",
    }
    if old_judge_model is not None:
        old_row["judge_model"] = old_judge_model
    checkpoint.write_text(json.dumps(old_row) + "\n", encoding="utf-8")
    eval_results = [
        {
            "id": "q01",
            "question": "Q1",
            "answer": "A",
            "ground_truth": "G",
            "answerable": True,
            "contexts": ["C"],
        }
    ]
    monkeypatch.setattr(ragas_eval, "build_ragas_llm", lambda api_key, model: object())
    monkeypatch.setattr(
        ragas_eval,
        "build_ragas_extra_metrics",
        lambda llm: {"answer_accuracy": FakeMetric(0.8)},
    )
    result = run_ragas_extra_evaluation(
        eval_results,
        api_key="unused",
        model="gemma-4-26b-a4b-it",
        checkpoint_path=checkpoint,
    )
    assert result[0]["judge_model"] == "gemma-4-26b-a4b-it"
    assert result[0]["answer_accuracy"] == 0.8


def test_retryable_error_detection_uses_status_and_cause_chain():
    assert ragas_eval._is_retryable_error(StatusError("boom", status_code=503))
    assert ragas_eval._is_retryable_error(StatusError("boom", code=429))
    assert not ragas_eval._is_retryable_error(
        StatusError("bad request", status_code=400)
    )

    wrapper = RuntimeError("wrapped failure")
    wrapper.__cause__ = StatusError("unavailable", code=503)
    assert ragas_eval._is_retryable_error(wrapper)
    assert not ragas_eval._is_retryable_error(RuntimeError("validation failed"))


def test_format_error_includes_wrapped_cause_chain():
    root = StatusError("503 UNAVAILABLE", code=503)
    wrapper = RuntimeError("wrapped failure")
    wrapper.__cause__ = root
    text = ragas_eval._format_error(wrapper)
    assert "RuntimeError: wrapped failure" in text
    assert "StatusError: 503 UNAVAILABLE" in text


def test_score_ragas_rows_retries_retryable_error_and_succeeds():
    rows = [
        {
            "id": "q01",
            "question": "Q1",
            "answer": "A1",
            "ground_truth": "G1",
            "contexts": ["C1"],
        }
    ]
    metric = FlakyMetric()
    scored = asyncio.run(
        score_ragas_rows_async(
            rows,
            {"faithfulness": metric},
            concurrency=1,
            max_retries=2,
            retry_delay_seconds=0,
        )
    )
    assert metric.calls == 2
    assert scored[0]["faithfulness"] == 0.8
    assert "faithfulness_error" not in scored[0]


def test_score_ragas_rows_does_not_retry_non_retryable_client_error():
    rows = [
        {
            "id": "q01",
            "question": "Q1",
            "answer": "A1",
            "ground_truth": "G1",
            "contexts": ["C1"],
        }
    ]
    metric = BadRequestMetric()
    scored = asyncio.run(
        score_ragas_rows_async(
            rows,
            {"faithfulness": metric},
            concurrency=1,
            max_retries=2,
            retry_delay_seconds=0,
        )
    )
    assert metric.calls == 1
    assert scored[0]["faithfulness"] != scored[0]["faithfulness"]
    assert "400 INVALID_ARGUMENT" in scored[0]["faithfulness_error"]


def test_build_ragas_llm_uses_openai_compatible_gemini_endpoint(monkeypatch):
    captured = {}

    class FakeOpenAI:
        def __init__(self, **kwargs):
            captured["client_kwargs"] = kwargs
            captured["client"] = self

    def fake_llm_factory(model, **kwargs):
        captured["factory"] = (model, kwargs)
        return object()

    fake_openai = types.ModuleType("openai")
    fake_openai.OpenAI = FakeOpenAI
    fake_ragas = types.ModuleType("ragas")
    fake_ragas_llms = types.ModuleType("ragas.llms")
    fake_ragas_llms.llm_factory = fake_llm_factory
    fake_ragas.llms = fake_ragas_llms

    monkeypatch.setitem(sys.modules, "openai", fake_openai)
    monkeypatch.setitem(sys.modules, "ragas", fake_ragas)
    monkeypatch.setitem(sys.modules, "ragas.llms", fake_ragas_llms)

    result = ragas_eval.build_ragas_llm("secret-key", model="gemini-test")
    assert result is not None
    assert captured["client_kwargs"] == {
        "api_key": "secret-key",
        "base_url": ragas_eval.GEMINI_OPENAI_BASE_URL,
        "max_retries": 0,
        "timeout": 120.0,
    }
    model, factory_kwargs = captured["factory"]
    assert model == "gemini-test"
    assert factory_kwargs["provider"] == "openai"
    assert factory_kwargs["client"] is captured["client"]
    assert factory_kwargs["max_tokens"] == 2048


def test_build_ragas_llm_disables_and_strips_gemma_thinking(monkeypatch):
    captured = {}
    sentinel_client = object()

    class FakeOpenAI:
        def __init__(self, **kwargs):
            captured["client_kwargs"] = kwargs

    def fake_llm_factory(model, **kwargs):
        captured["factory"] = (model, kwargs)
        return object()

    fake_openai = types.ModuleType("openai")
    fake_openai.OpenAI = FakeOpenAI
    fake_ragas = types.ModuleType("ragas")
    fake_ragas_llms = types.ModuleType("ragas.llms")
    fake_ragas_llms.llm_factory = fake_llm_factory
    fake_ragas.llms = fake_ragas_llms

    monkeypatch.setitem(sys.modules, "openai", fake_openai)
    monkeypatch.setitem(sys.modules, "ragas", fake_ragas)
    monkeypatch.setitem(sys.modules, "ragas.llms", fake_ragas_llms)
    monkeypatch.setattr(
        ragas_eval, "_make_thought_stripping_http_client", lambda: sentinel_client
    )

    ragas_eval.build_ragas_llm("secret-key", model="gemma-4-26b-a4b-it")
    assert captured["client_kwargs"]["http_client"] is sentinel_client
    factory_kwargs = captured["factory"][1]
    assert factory_kwargs["extra_body"] == {"reasoning_effort": "minimal"}
    assert factory_kwargs["max_tokens"] == 2048


def test_run_coroutine_works_without_and_with_running_loop():
    async def value():
        return 42

    assert ragas_eval._run_coroutine(value()) == 42

    async def inside_running_loop():
        return ragas_eval._run_coroutine(value())

    assert asyncio.run(inside_running_loop()) == 42


def test_write_ragas_csv(tmp_path):
    path = write_ragas_csv(
        tmp_path / "scores.csv",
        [{"id": "q01", "faithfulness": 0.9}, {"id": "q02", "context_recall": 0.5}],
    )
    text = path.read_text(encoding="utf-8")
    assert "id,faithfulness,context_recall" in text
    assert "q01,0.9," in text
    assert "q02,,0.5" in text
