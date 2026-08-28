from pathlib import Path

from click.testing import CliRunner

from vectorbench.cli import cli

REPO_ROOT = Path(__file__).resolve().parent.parent
SAMPLE_DATASET = REPO_ROOT / "datasets" / "sample.json"


def test_list_adapters() -> None:
    runner = CliRunner()
    result = runner.invoke(cli, ["list-adapters"])

    assert result.exit_code == 0
    assert "chroma" in result.output
    assert "qdrant" in result.output
    assert "pgvector" in result.output


def test_run_chroma_and_qdrant_against_sample_dataset(tmp_path: Path) -> None:
    runner = CliRunner()

    result = runner.invoke(
        cli,
        [
            "run",
            "--dataset", str(SAMPLE_DATASET),
            "--adapters", "chroma,qdrant",
            "--workdir", str(tmp_path),
        ],
    )

    assert result.exit_code == 0, result.output
    assert "chroma:" in result.output
    assert "qdrant:" in result.output
    assert "VectorBench comparison" in result.output


def test_run_writes_json_report_to_file(tmp_path: Path) -> None:
    runner = CliRunner()
    output = tmp_path / "report.json"

    result = runner.invoke(
        cli,
        [
            "run",
            "--dataset", str(SAMPLE_DATASET),
            "--adapters", "chroma",
            "--workdir", str(tmp_path / "work"),
            "--format", "json",
            "--output", str(output),
        ],
    )

    assert result.exit_code == 0, result.output
    assert output.exists()
    assert '"adapter_name": "chroma"' in output.read_text(encoding="utf-8")


def test_unknown_adapter_fails_clearly(tmp_path: Path) -> None:
    runner = CliRunner()
    result = runner.invoke(
        cli,
        ["run", "--dataset", str(SAMPLE_DATASET), "--adapters", "made-up-db", "--workdir", str(tmp_path)],
    )

    assert result.exit_code != 0
    assert "Unknown adapter" in result.output


def test_pgvector_without_dsn_fails_clearly(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.delenv("VECTORBENCH_PG_DSN", raising=False)
    runner = CliRunner()
    result = runner.invoke(
        cli,
        ["run", "--dataset", str(SAMPLE_DATASET), "--adapters", "pgvector", "--workdir", str(tmp_path)],
    )

    assert result.exit_code != 0
    assert "pg-dsn" in result.output.lower()
