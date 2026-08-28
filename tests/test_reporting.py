import json

from vectorbench.reporting import build_comparison_report
from vectorbench.runner import BenchmarkResult

RESULTS = [
    BenchmarkResult("chroma", "sample", 5, 20, 6, 0.010, 1.2, 2.5, 0.9, 45.0),
    BenchmarkResult("qdrant", "sample", 5, 20, 6, 0.008, 0.9, 1.8, 0.95, 50.0),
]


def test_markdown_report_lists_every_adapter() -> None:
    report = build_comparison_report(RESULTS, output_format="markdown")

    assert "chroma" in report
    assert "qdrant" in report
    assert "winner" in report.lower()


def test_markdown_report_handles_missing_rss() -> None:
    result = BenchmarkResult("chroma", "sample", 5, 20, 6, 0.010, 1.2, 2.5, 0.9, None)
    report = build_comparison_report([result], output_format="markdown")
    assert "n/a" in report


def test_empty_results_report_does_not_crash() -> None:
    report = build_comparison_report([], output_format="markdown")
    assert "no results" in report


def test_json_report_round_trips() -> None:
    parsed = json.loads(build_comparison_report(RESULTS, output_format="json"))
    assert len(parsed["results"]) == 2
    assert parsed["results"][0]["adapter_name"] == "chroma"
