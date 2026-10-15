"""Local, read-only Streamlit dashboard for saved retrieval evaluation runs."""

from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st

from evaluation.dashboard_data import (
    RESULTS_PATH,
    comparison_warnings,
    format_metric,
    load_results,
    missed_expected_sources,
    present_run_metrics,
)


def _run_label(run: dict[str, Any]) -> str:
    metrics = present_run_metrics(run)
    return (
        f"{metrics['run_id']} | {metrics['evaluated_at']} | "
        f"top_k={metrics['top_k']} | {run['_source_file']}"
    )


def _source_label(source: dict[str, Any]) -> str:
    return (
        f"document {source.get('document_id', 'N/A')}, "
        f"page {source.get('page_number', 'N/A')}, "
        f"chunk {source.get('chunk_index', 'N/A')}"
    )


def _question_rows(run: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for question in run["questions"]:
        if not isinstance(question, dict):
            continue
        missed = missed_expected_sources(question)
        metrics = question.get("metrics")
        if not isinstance(metrics, dict):
            metrics = {}
        rows.append(
            {
                "Question": question.get("question_id", "N/A"),
                "Category": question.get("category", "N/A"),
                "Status": question.get("status", "N/A"),
                "Recall": format_metric(metrics.get("recall_at_k"), percent=True),
                "MRR": format_metric(metrics.get("reciprocal_rank")),
                "Failure detail": question.get("error", "N/A"),
                "Missed expected sources": (
                    "N/A" if missed is None else "; ".join(_source_label(item) for item in missed) or "None"
                ),
            }
        )
    return rows


def _show_run(run: dict[str, Any]) -> None:
    overview = present_run_metrics(run)
    st.subheader(overview["run_id"])
    metadata = st.columns(4)
    metadata[0].metric("Dataset version", overview["dataset_version"])
    metadata[1].metric("top_k", overview["top_k"])
    metadata[2].metric("Evaluated questions", overview["evaluated_questions"])
    metadata[3].metric("Evaluated at", overview["evaluated_at"])

    metrics = st.columns(5)
    metrics[0].metric(overview["recall_label"], format_metric(overview["recall"], percent=True))
    metrics[1].metric("MRR", format_metric(overview["mrr"]))
    metrics[2].metric("Mean latency (ms)", format_metric(overview["latency_mean_ms"]))
    metrics[3].metric("Median latency (ms)", format_metric(overview["latency_median_ms"]))
    metrics[4].metric("Max latency (ms)", format_metric(overview["latency_max_ms"]))

    failures = st.columns(4)
    failures[0].metric("Total request failures", str(overview["failures"]) if overview["failures"] is not None else "N/A")
    failures[1].metric("HTTP failures", str(overview["http_failures"]) if overview["http_failures"] is not None else "N/A")
    failures[2].metric("Connection failures", str(overview["connection_failures"]) if overview["connection_failures"] is not None else "N/A")
    failures[3].metric("Evaluation errors", str(overview["evaluation_errors"]) if overview["evaluation_errors"] is not None else "N/A")

    scope = run.get("summary", {}).get("metric_scope") if isinstance(run.get("summary"), dict) else None
    st.info(
        scope
        or "Retrieval-only metrics. They do not measure generated-answer correctness or faithfulness."
    )
    coverage = overview["unanswerable_coverage"]
    st.caption(
        "Unanswerable retrieval coverage: "
        f"{format_metric(coverage, percent=True)}. This measures returned chunks, "
        "not abstention quality."
    )

    rows = _question_rows(run)
    if not rows:
        st.warning("No per-question records are available in this run.")
        return
    st.dataframe(rows, use_container_width=True, hide_index=True)

    question_ids = [row["Question"] for row in rows]
    selected_id = st.selectbox("Inspect question", question_ids, key=f"question-{run['_source_file']}")
    question = next(
        item for item in run["questions"]
        if isinstance(item, dict) and item.get("question_id", "N/A") == selected_id
    )
    st.markdown(f"**Category:** {question.get('category', 'N/A')}  ")
    st.markdown(f"**Question:** {question.get('question', 'N/A')}")
    st.markdown(f"**Status:** {question.get('status', 'N/A')}  ")
    st.markdown(f"**Latency:** {format_metric(question.get('latency_ms'))} ms")

    expected = question.get("expected_sources")
    if isinstance(expected, list):
        st.markdown("**Expected sources**")
        if expected:
            st.write([_source_label(item) for item in expected if isinstance(item, dict)] or ["N/A"])
        else:
            st.write("None labeled (unanswerable question).")
    else:
        st.write("Expected sources: N/A")

    missed = missed_expected_sources(question)
    if missed:
        st.error("Missed relevant source(s): " + "; ".join(_source_label(item) for item in missed))
    elif missed is None:
        st.warning("Expected-source coverage cannot be determined from this record.")

    retrieved = question.get("retrieved")
    if not isinstance(retrieved, list) or not retrieved:
        st.write("Retrieved chunks: N/A" if retrieved is None else "No chunks retrieved.")
        return
    retrieved_rows = []
    for item in retrieved:
        if not isinstance(item, dict):
            continue
        retrieved_rows.append(
            {
                "Rank": item.get("rank", "N/A"),
                "Source": _source_label(item),
                "Similarity": format_metric(item.get("cosine_similarity")),
                "Text": item.get("text", "N/A"),
            }
        )
    st.markdown("**Retrieved chunks**")
    st.dataframe(retrieved_rows, use_container_width=True, hide_index=True)


def _show_comparison(runs: list[dict[str, Any]]) -> None:
    if len(runs) < 2:
        return
    st.subheader("Selected run comparison")
    for warning in comparison_warnings(runs):
        st.warning(warning)

    comparison_rows = []
    for run in runs:
        metrics = present_run_metrics(run)
        comparison_rows.append(
            {
                "Run": metrics["run_id"],
                "Dataset version": metrics["dataset_version"],
                "top_k": metrics["top_k"],
                "Evaluated at": metrics["evaluated_at"],
                "Evaluated questions": metrics["evaluated_questions"],
                "Recall": format_metric(metrics["recall"], percent=True),
                "MRR": format_metric(metrics["mrr"]),
                "Mean latency (ms)": format_metric(metrics["latency_mean_ms"]),
            }
        )
    st.dataframe(comparison_rows, use_container_width=True, hide_index=True)


def _show_history(runs: list[dict[str, Any]]) -> None:
    trend_runs = [
        run
        for run in runs
        if (
            present_run_metrics(run)["recall"] is not None
            or present_run_metrics(run)["mrr"] is not None
        )
    ]
    if len(trend_runs) < 2:
        st.caption("Historical trends appear when multiple saved evaluation runs are available.")
        return
    st.subheader("Historical retrieval trends")
    for warning in comparison_warnings(trend_runs):
        st.warning(warning)
    history = []
    for run in trend_runs:
        metrics = present_run_metrics(run)
        history.append(
            {
                "Evaluated at": metrics["evaluated_at"],
                "Run": metrics["run_id"],
                metrics["recall_label"]: metrics["recall"],
                "MRR": metrics["mrr"],
            }
        )
    frame = pd.DataFrame(history).set_index("Evaluated at")
    st.line_chart(frame[[column for column in frame.columns if column != "Run"]])


def main() -> None:
    st.set_page_config(page_title="RAG Retrieval Evaluation", layout="wide")
    st.title("RAG Retrieval Evaluation")
    st.caption(f"Local, read-only view of saved retrieval runs in `{RESULTS_PATH}`")

    runs, warnings = load_results(RESULTS_PATH)
    for warning in warnings:
        st.warning(warning)
    if not runs:
        st.info("No valid evaluation result files found. Save a run to evaluation/results/ and refresh.")
        return

    with st.sidebar:
        st.header("Evaluation runs")
        options = {_run_label(run): run for run in runs}
        selected_labels = st.multiselect(
            "Select runs",
            options=list(options),
            default=[list(options)[-1]],
        )
    selected_runs = [options[label] for label in selected_labels]
    if not selected_runs:
        st.info("Select at least one saved run to inspect.")
    else:
        _show_comparison(selected_runs)
        for run in selected_runs:
            _show_run(run)
    _show_history(runs)


if __name__ == "__main__":
    main()