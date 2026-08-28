from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Optional

import click

from vectorbench.datasets import load_dataset
from vectorbench.embeddings import hash_embed
from vectorbench.errors import VectorBenchError
from vectorbench.reporting import build_comparison_report
from vectorbench.runner import AdapterFactory, run_benchmark

KNOWN_ADAPTERS = ("chroma", "qdrant", "pgvector")


def _adapter_factory(name: str, base: Path, dimensions: int, pg_dsn: Optional[str]) -> AdapterFactory:
    if name == "chroma":
        from vectorbench.adapters.chroma import ChromaAdapter

        return lambda: ChromaAdapter(base / "chroma")
    if name == "qdrant":
        from vectorbench.adapters.qdrant import QdrantAdapter

        return lambda: QdrantAdapter(base / "qdrant", dimensions)
    if name == "pgvector":
        from vectorbench.adapters.pgvector import PgVectorAdapter

        if not pg_dsn:
            raise click.ClickException("pgvector requires --pg-dsn or VECTORBENCH_PG_DSN")
        return lambda: PgVectorAdapter(pg_dsn, dimensions)
    raise click.ClickException(f"Unknown adapter '{name}' — choose from {', '.join(KNOWN_ADAPTERS)}")


@click.group()
def cli() -> None:
    """VectorBench — compare vector databases on recall@k, latency, and resource usage."""


@cli.command("list-adapters")
def list_adapters_command() -> None:
    """List the adapters this build knows about."""
    for name in KNOWN_ADAPTERS:
        click.echo(name)


@cli.command("run")
@click.option("--dataset", type=click.Path(path_type=Path), default=Path("datasets/sample.json"))
@click.option("--adapters", default="chroma,qdrant", help="Comma-separated: chroma,qdrant,pgvector")
@click.option("--k", type=int, default=10)
@click.option("--dimensions", type=int, default=64)
@click.option("--pg-dsn", default=None, envvar="VECTORBENCH_PG_DSN")
@click.option(
    "--workdir",
    type=click.Path(path_type=Path),
    default=None,
    help="Where embedded Chroma/Qdrant storage is created. Defaults to a temp directory.",
)
@click.option("--format", "output_format", type=click.Choice(["markdown", "json"]), default="markdown")
@click.option("--output", type=click.Path(path_type=Path), default=None)
def run_command(
    dataset: Path,
    adapters: str,
    k: int,
    dimensions: int,
    pg_dsn: Optional[str],
    workdir: Optional[Path],
    output_format: str,
    output: Optional[Path],
) -> None:
    """Benchmark the given adapters against the same dataset and report the results."""
    names = [name.strip() for name in adapters.split(",") if name.strip()]
    ds = load_dataset(dataset, embed=lambda texts: hash_embed(texts, dimensions))

    def _run(base: Path) -> None:
        results = []
        for name in names:
            factory = _adapter_factory(name, base, dimensions, pg_dsn)
            result = run_benchmark(factory, ds, k=k)
            results.append(result)
            click.echo(
                f"{name}: build={result.index_build_seconds:.3f}s "
                f"p50={result.latency_p50_ms:.2f}ms recall@{k}={result.mean_recall_at_k:.0%}"
            )

        report = build_comparison_report(results, output_format=output_format)
        if output:
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(report, encoding="utf-8")
            click.echo(f"Report written to {output}")
        else:
            click.echo(report)

    if workdir:
        workdir.mkdir(parents=True, exist_ok=True)
        _run(workdir)
    else:
        with tempfile.TemporaryDirectory() as tmp:
            _run(Path(tmp))


def main() -> None:
    try:
        cli()
    except VectorBenchError as exc:
        raise SystemExit(f"error: {exc}")


if __name__ == "__main__":
    main()
