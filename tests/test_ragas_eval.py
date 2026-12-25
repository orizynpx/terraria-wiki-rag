import asyncio
import json
from types import SimpleNamespace

from terraria_rag import ragas_eval
from terraria_rag.ragas_eval import (
    build_ragas_input_rows,
    row_is_complete,
    run_ragas_evaluation,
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


def test_run_ragas_evaluation_resumes_completed_checkpoint_rows(tmp_path, monkeypatch):
    checkpoint = tmp_path / "ragas_rows.jsonl"
    completed = {
        "id": "q01",
        "question": "Q1",
        "faithfulness": 1.0,
        "context_precision": 0.9,
        "context_recall": 1.0,
        "factual_correctness": 0.7,
    }
    failed = {
        "id": "q02",
        "question": "Q2",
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


def test_write_ragas_csv(tmp_path):
    path = write_ragas_csv(
        tmp_path / "scores.csv",
        [{"id": "q01", "faithfulness": 0.9}, {"id": "q02", "context_recall": 0.5}],
    )
    text = path.read_text(encoding="utf-8")
    assert "id,faithfulness,context_recall" in text
    assert "q01,0.9," in text
    assert "q02,,0.5" in text
