import json
import urllib.error
from collections import Counter
from pathlib import Path
from typing import Any

import pytest

from evaluation.runner import (
    DatasetValidationError,
    SearchClient,
    load_dataset,
    run_evaluation,
    save_results,
    validate_dataset,
)


DATASET_PATH = Path(__file__).parent.parent / "evaluation" / "datasets" / "rag_eval_v1.json"
EVALUATED_AT = "2026-10-13T17:00:00Z"


def _dataset() -> dict[str, Any]:
    questions = []
    for index in range(5):
        questions.append(
            {
                "id": f"fact-{index:02d}",
                "category": "straightforward_factual",
                "question": f"Answerable question {index}",
                "expected_answerability": "answerable",
                "expected_facts": ["A labeled fact."],
                "relevant_sources": [
                    {"document_id": 1, "page_number": 1, "chunk_index": 0}
                ],
            }
        )
    for category, prefix in (
        ("paraphrased", "para"),
        ("difficult_multi_concept", "multi"),
    ):
        for index in range(5):
            questions.append(
                {
                    "id": f"{prefix}-{index:02d}",
                    "category": category,
                    "question": f"Answerable question {prefix} {index}",
                    "expected_answerability": "answerable",
                    "expected_facts": ["A labeled fact."],
                    "relevant_sources": [
                        {"document_id": 1, "page_number": 1, "chunk_index": 0}
                    ],
                }
            )
    for index in range(5):
        questions.append(
            {
                "id": f"unsupported-{index:02d}",
                "category": "unsupported",
                "question": f"Unsupported question {index}",
                "expected_answerability": "unanswerable",
                "expected_facts": [],
                "relevant_sources": [],
                "abstention_reason": "The dataset has no evidence for this.",
            }
        )
    return {
        "dataset_version": "1.0.0",
        "document": {"document_id": 1, "title": "Test document", "filename": "test.pdf"},
        "source_coordinate": "document_id + page_number + chunk_index",
        "default_top_k": 3,
        "questions": questions,
    }


class FakeResponse:
    def __init__(self, payload: Any, status: int = 200) -> None:
        self.status = status
        self._payload = json.dumps(payload).encode()

    def __enter__(self) -> "FakeResponse":
        return self

    def __exit__(self, *args: Any) -> None:
        return None

    def read(self) -> bytes:
        return self._payload


class FakeOpener:
    def __init__(self, handler) -> None:
        self.handler = handler
        self.calls: list[dict[str, Any]] = []

    def __call__(self, request, timeout: float) -> FakeResponse:
        payload = json.loads(request.data)
        self.calls.append(
            {
                "url": request.full_url,
                "method": request.get_method(),
                "headers": request.headers,
                "payload": payload,
                "timeout": timeout,
            }
        )
        response = self.handler(payload)
        return response if isinstance(response, FakeResponse) else FakeResponse(response)


def _ranked_results() -> dict[str, Any]:
    return {
        "results": [
            {
                "text": "A different passage.",
                "document_id": 1,
                "document_title": "Test document",
                "page_number": 1,
                "chunk_index": 1,
                "cosine_similarity": 0.91,
            },
            {
                "text": "The labeled passage.",
                "document_id": 1,
                "document_title": "Test document",
                "page_number": 1,
                "chunk_index": 0,
                "cosine_similarity": 0.82,
            },
        ]
    }


def test_real_dataset_validates_with_expected_question_distribution() -> None:
    dataset = load_dataset(DATASET_PATH)
    counts = Counter(question["category"] for question in dataset["questions"])

    assert len(dataset["questions"]) == 20
    assert counts == {
        "straightforward_factual": 5,
        "paraphrased": 5,
        "difficult_multi_concept": 5,
        "unsupported": 5,
    }


def test_runner_calls_search_and_calculates_answerable_metrics_and_unanswerable_coverage(
    tmp_path: Path,
) -> None:
    dataset = _dataset()
    opener = FakeOpener(lambda payload: _ranked_results())
    client = SearchClient("http://localhost:8000/", timeout=2.5, opener=opener)

    results = run_evaluation(
        dataset,
        client,
        top_k=3,
        run_id="run-123",
        evaluated_at=EVALUATED_AT,
    )

    assert len(opener.calls) == 20
    assert opener.calls[0]["url"] == "http://localhost:8000/search"
    assert opener.calls[0]["method"] == "POST"
    assert opener.calls[0]["timeout"] == 2.5
    assert opener.calls[0]["payload"] == {
        "question": "Answerable question 0",
        "document_id": 1,
        "top_k": 3,
    }
    summary = results["summary"]
    assert summary["answerable_retrieval_metrics"] == {
        "questions_evaluated": 15,
        "recall_at_k": {"k": 3, "value": 1.0},
        "mrr": 0.5,
    }
    assert summary["unanswerable_retrieval_coverage"]["questions_with_any_retrieval"] == 5
    assert summary["unanswerable_retrieval_coverage"]["coverage"] == 1.0
    assert results["questions"][0]["retrieved"][1]["rank"] == 2
    assert results["questions"][0]["metrics"] == {
        "recall_at_k": 1.0,
        "reciprocal_rank": 0.5,
    }
    assert results["questions"][-1]["metrics"] == {"retrieval_coverage": True}

    output = save_results(results, tmp_path)
    saved = json.loads(output.read_text(encoding="utf-8"))
    assert saved["run_id"] == "run-123"
    assert saved["dataset_version"] == "1.0.0"
    assert saved["top_k"] == 3


def test_empty_search_results_are_not_required_for_unanswerable_questions() -> None:
    opener = FakeOpener(lambda payload: {"results": []})
    results = run_evaluation(
        _dataset(),
        SearchClient("http://localhost:8000", timeout=1, opener=opener),
        top_k=3,
        run_id="empty-run",
        evaluated_at=EVALUATED_AT,
    )

    coverage = results["summary"]["unanswerable_retrieval_coverage"]
    assert coverage["questions_with_any_retrieval"] == 0
    assert coverage["coverage"] == 0.0
    assert results["summary"]["answerable_retrieval_metrics"]["recall_at_k"]["value"] == 0.0


def test_http_and_connection_failures_are_counted_without_stopping_the_run() -> None:
    calls = 0

    def opener(request, timeout):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise urllib.error.HTTPError(request.full_url, 503, "Unavailable", {}, None)
        if calls == 2:
            raise urllib.error.URLError("connection refused")
        return FakeResponse({"results": []})

    results = run_evaluation(
        _dataset(),
        SearchClient("http://localhost:8000", timeout=1, opener=opener),
        top_k=3,
        run_id="failure-run",
        evaluated_at=EVALUATED_AT,
    )
    summary = results["summary"]

    assert summary["http_failures"] == 1
    assert summary["connection_failures"] == 1
    assert summary["successful_requests"] == 18
    assert results["questions"][0]["http_status"] == 503
    assert results["questions"][1]["status"] == "connection_failure"


def test_invalid_search_response_is_reported_as_evaluation_error() -> None:
    opener = FakeOpener(lambda payload: {"unexpected": []})
    results = run_evaluation(
        _dataset(),
        SearchClient("http://localhost:8000", timeout=1, opener=opener),
        top_k=3,
        run_id="invalid-response-run",
        evaluated_at=EVALUATED_AT,
    )

    assert results["summary"]["evaluation_errors"] == 20
    assert results["summary"]["successful_requests"] == 0
    assert results["questions"][0]["status"] == "evaluation_error"


def test_dataset_validation_rejects_invalid_category_counts_before_requests() -> None:
    dataset = _dataset()
    dataset["questions"][0]["category"] = "paraphrased"
    opener = FakeOpener(lambda payload: {"results": []})

    with pytest.raises(DatasetValidationError):
        run_evaluation(
            dataset,
            SearchClient("http://localhost:8000", timeout=1, opener=opener),
            top_k=3,
            run_id="invalid-dataset-run",
            evaluated_at=EVALUATED_AT,
        )

    assert opener.calls == []


def test_top_k_is_bounded_to_search_api_limits() -> None:
    with pytest.raises(ValueError, match="top_k"):
        run_evaluation(
            _dataset(),
            SearchClient("http://localhost:8000", timeout=1, opener=FakeOpener(lambda _: {})),
            top_k=11,
            run_id="bad-top-k-run",
            evaluated_at=EVALUATED_AT,
        )
