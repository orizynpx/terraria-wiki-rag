import asyncio
from types import SimpleNamespace

from terraria_rag.ragas_eval import (
    build_ragas_input_rows,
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


def test_write_ragas_csv(tmp_path):
    path = write_ragas_csv(
        tmp_path / "scores.csv",
        [{"id": "q01", "faithfulness": 0.9}, {"id": "q02", "context_recall": 0.5}],
    )
    text = path.read_text(encoding="utf-8")
    assert "id,faithfulness,context_recall" in text
    assert "q01,0.9," in text
    assert "q02,,0.5" in text
