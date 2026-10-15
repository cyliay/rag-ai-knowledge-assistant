import json
from pathlib import Path
from typing import Any

from evaluation.dashboard_data import (
    comparison_warnings,
    format_metric,
    load_results,
    missed_expected_sources,
    present_run_metrics,
)


def _run(**overrides: Any) -> dict[str, Any]:
    result = {
        "run_id": "run-a",
        "evaluated_at": "2026-10-13T17:00:00Z",
        "dataset_version": "1.0.0",
        "top_k": 3,
        "summary": {
            "questions_total": 20,
            "http_failures": 0,
            "connection_failures": 0,
            "evaluation_errors": 0,
            "latency_ms": {"mean": 100.0, "median": 90.0, "max": 200.0},
            "answerable_retrieval_metrics": {
                "questions_evaluated": 15,
                "recall_at_k": {"k": 3, "value": 0.9},
                "mrr": 0.8,
            },
            "unanswerable_retrieval_coverage": {"coverage": 0.4},
        },
        "questions": [],
    }
    result.update(overrides)
    return result


def test_load_results_reads_json_and_reports_bad_files(tmp_path: Path) -> None:
    valid = _run()
    (tmp_path / "valid.json").write_text(json.dumps(valid), encoding="utf-8")
    (tmp_path / "broken.json").write_text("{invalid", encoding="utf-8")
    (tmp_path / "array.json").write_text("[]", encoding="utf-8")

    runs, warnings = load_results(tmp_path)

    assert len(runs) == 1
    assert runs[0]["run_id"] == "run-a"
    assert runs[0]["_source_file"] == "valid.json"
    assert len(warnings) == 2


def test_missing_metric_fields_present_as_na_not_zero() -> None:
    overview = present_run_metrics(
        {
            "run_id": "partial",
            "dataset_version": "1.0.0",
            "top_k": 5,
            "questions": [{}, {}],
            "summary": {"questions_total": 2},
        }
    )

    assert overview["recall"] is None
    assert overview["mrr"] is None
    assert overview["latency_mean_ms"] is None
    assert overview["failures"] is None
    assert overview["evaluated_questions"] == "2"
    assert format_metric(overview["recall"], percent=True) == "N/A"


def test_comparison_allows_different_top_k_and_warns_on_dataset_and_counts() -> None:
    first = _run()
    second = _run(
        run_id="run-b",
        top_k=5,
        dataset_version="2.0.0",
        summary={"questions_total": 18},
    )

    warnings = comparison_warnings([first, second])

    assert len(warnings) == 2
    assert "dataset versions" in warnings[0]
    assert "question counts" in warnings[1]
    assert present_run_metrics(second)["top_k"] == "5"


def test_expected_source_miss_uses_coordinates_not_similarity_or_text() -> None:
    question = {
        "expected_answerability": "answerable",
        "expected_sources": [
            {"document_id": 1, "page_number": 1, "chunk_index": 4},
            {"document_id": 1, "page_number": 1, "chunk_index": 5},
        ],
        "retrieved": [
            {
                "rank": 1,
                "document_id": 1,
                "page_number": 1,
                "chunk_index": 5,
                "cosine_similarity": 0.5,
            }
        ],
    }

    assert missed_expected_sources(question) == [
        {"document_id": 1, "page_number": 1, "chunk_index": 4}
    ]


def test_expected_source_coverage_is_unknown_for_malformed_coordinates() -> None:
    question = {
        "expected_answerability": "answerable",
        "expected_sources": [{"document_id": 1, "page_number": 1}],
        "retrieved": [],
    }

    assert missed_expected_sources(question) is None


def test_failed_request_is_not_reported_as_a_retrieval_miss() -> None:
    question = {
        "expected_answerability": "answerable",
        "expected_sources": [{"document_id": 1, "page_number": 1, "chunk_index": 4}],
        "retrieved": [],
        "status": "connection_failure",
    }

    assert missed_expected_sources(question) is None


def test_missing_result_directory_is_reported(tmp_path: Path) -> None:
    runs, warnings = load_results(tmp_path / "does-not-exist")

    assert runs == []
    assert warnings == []