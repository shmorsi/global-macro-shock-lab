"""Command line: ``uv run wsl --help``."""

from __future__ import annotations

from collections import Counter
from typing import TYPE_CHECKING, Annotated, Any

import typer

if TYPE_CHECKING:
    from datetime import datetime

    from wsl.live.data import LiveData

app = typer.Typer(no_args_is_help=True, add_completion=False, pretty_exceptions_enable=False)
data_app = typer.Typer(no_args_is_help=True, help="Data layer: fetch, build, report.")
events_app = typer.Typer(no_args_is_help=True, help="Event lists we construct ourselves.")
validate_app = typer.Typer(no_args_is_help=True, help="Method validation reports.")
export_app = typer.Typer(no_args_is_help=True, help="Pages and files built from results.")
report_app = typer.Typer(no_args_is_help=True, help="Documents generated from the results.")
live_app = typer.Typer(no_args_is_help=True,
                       help="Live pre-registered forecasts (config/live.yaml, protocol §8).")
app.add_typer(data_app, name="data")
app.add_typer(events_app, name="events")
app.add_typer(validate_app, name="validate")
app.add_typer(export_app, name="export")
app.add_typer(live_app, name="live")
app.add_typer(report_app, name="report")
rag_app = typer.Typer(no_args_is_help=True,
                      help="Ask the decisions: search Fed and BoC statements.")
app.add_typer(rag_app, name="rag")
stance_app = typer.Typer(no_args_is_help=True,
                         help="Policy stance: LoRA fine-tuning against TF-IDF.")
app.add_typer(stance_app, name="stance")


@data_app.command("fetch")
def data_fetch(
    source: Annotated[list[str] | None, typer.Option(help="Limit to these groups.")] = None,
    repin: Annotated[bool, typer.Option(help="Adopt new bytes when a source changed.")] = False,
) -> None:
    """Download every artifact into data/raw and record hashes in data/manifest.json."""
    from wsl.data.fetch import fetch

    outcomes = fetch(only=set(source) if source else None, repin=repin)
    for o in outcomes:
        if o.status not in ("unchanged", "pinned_new"):
            typer.echo(f"{o.status:<20} {o.key}  {o.detail}")
    typer.echo(f"\n{dict(Counter(o.status for o in outcomes))}")
    if any(o.status == "failed" for o in outcomes):
        raise typer.Exit(code=1)


@data_app.command("prune")
def data_prune() -> None:
    """Remove manifest entries the registry no longer refers to (raw files are kept)."""
    from wsl.data.fetch import prune

    for key in prune():
        typer.echo(f"dropped {key}")


@data_app.command("build")
def data_build() -> None:
    """Parse pinned raw files -> validated parquet in data/clean -> DuckDB."""
    from wsl.data.build import build

    summary = build()
    for line in summary:
        typer.echo(line)


@data_app.command("report")
def data_report() -> None:
    """Write docs/DATA_QUALITY.md from the built data."""
    from wsl.data.quality import write_report

    path = write_report()
    typer.echo(f"wrote {path}")


@events_app.command("boc-fad")
def events_boc_fad(
    crawl: Annotated[
        bool, typer.Option(help="Re-download all pages from bankofcanada.ca (~1,100 requests).")
    ] = False,
) -> None:
    """Build data/events/boc_fad.csv from BoC press releases and validate it."""
    from wsl.shocks.boc_fad import build_fad_list

    for line in build_fad_list(crawl=crawl):
        typer.echo(line)


@app.command("replicate")
def replicate() -> None:
    """M3: replication table, placebo tests, BoC proxy validation -> docs/REPLICATION.md."""
    from wsl.analysis.report import write_report

    typer.echo(f"wrote {write_report()}")


@app.command("analyze")
def analyze() -> None:
    """M4: proxy BVAR vs LP, state dependence, Canada lens, exporters, network, robustness
    -> docs/RESULTS.md and results/m4/ (several minutes)."""
    from wsl.analysis.m4_report import write_report

    typer.echo(f"wrote {write_report()}")


@app.command("mlstudy")
def mlstudy(
    prepare_data: Annotated[
        bool, typer.Option("--prepare-data", help="Download the public series this study needs.")
    ] = False,
    validation: Annotated[bool, typer.Option(help="Model selection on 2015-2018.")] = False,
    final: Annotated[bool, typer.Option(help="The single run on the 2019-2026 test set.")] = False,
    report: Annotated[bool, typer.Option(help="Write docs/ML_STUDY.md, the figure and site data.")]
    = False,
    rerun_reason: Annotated[str | None, typer.Option(help="Required for any second final run.")]
    = None,
) -> None:
    """ml-study-v1: multi-task and quantile models under a protocol separate from M5."""
    from wsl.mlstudy import evaluate as ev
    from wsl.mlstudy import report as rep

    if prepare_data:
        from wsl.mlstudy.prepare import prepare

        summary = prepare()
        typer.echo(summary)
    if validation:
        out = ev.run_validation()
        typer.echo(f"validation done; chosen: {out['chosen']}")
    if final:
        out = ev.run_final(rerun_reason)
        typer.echo(f"final run done: mean {out['mean']['verdict']}; tail {out['tail']['verdict']}")
    if report:
        typer.echo(f"wrote {rep.write()}")


@app.command("evaluate")
def evaluate(
    validation: Annotated[bool, typer.Option(help="Model selection on 2015-2018.")] = False,
    final: Annotated[bool, typer.Option(help="The single run on the 2019-2026 test set.")] = False,
    report: Annotated[bool, typer.Option(help="Write docs/ML_BENCHMARK.md.")] = False,
    rerun_reason: Annotated[str | None, typer.Option(help="Required for any second final run.")]
    = None,
) -> None:
    """M5 ML benchmark under the pre-registered protocol."""
    from wsl.ml import evaluate as ev
    from wsl.ml import report as rep

    if validation:
        out = ev.run_validation()
        typer.echo(f"validation done; candidates: {out['candidates']}")
    if final:
        out = ev.run_final(rerun_reason)
        typer.echo(f"final run done: {out['verdict']}")
    if report or validation or final:
        typer.echo(f"wrote {rep.write()}")


@validate_app.command("simulation")
def validate_simulation() -> None:
    """Monte Carlo recovery of known impulse responses -> docs/SIMULATION.md (~1 minute)."""
    from wsl.estimation.validation_report import write

    typer.echo(f"wrote {write()}")


@export_app.command("site")
def export_site(
    local: Annotated[bool, typer.Option(help="Unfiltered export for your own use only.")] = False,
) -> None:
    """Web app data -> web/public/data/ (public licence filter) or data-local/."""
    from wsl.export.site import export

    typer.echo(f"wrote {export(public=not local)}")


@export_app.command("preview")
def export_preview() -> None:
    """Milestone preview page -> web/preview/index.html (~1 minute: reruns the simulations)."""
    from wsl.export.preview import write

    typer.echo(f"wrote {write()}")


@export_app.command("live")
def export_live() -> None:
    """Only web/public/data/live.json (no research data needed; used by the live workflow)."""
    from wsl.live.export import export_live_json

    typer.echo(f"wrote {export_live_json()}")


def _live_data(download: bool) -> tuple[dict[str, Any], LiveData, datetime]:
    """Fresh live inputs, or a clean stop when a download failed.

    Without ``FRED_API_KEY`` the FRED series come from FRED's public CSV, retried once, and
    then from the Board of Governors files FRED republishes if the CSV times out. GitHub's
    hosted runners were refused by FRED's website on 2026-11-11. The API is used when the
    key is set.
    """
    from wsl.live.data import config, failed_downloads, fred_route, live_cache, load
    from wsl.live.data import download as fetch_live
    from wsl.live.pending import ROUTE_TEXT
    from wsl.live.run import _now

    cfg, cache, now = config(), live_cache(), _now()
    if download:
        typer.echo(ROUTE_TEXT[fred_route()].replace("`", ""))
        if message := failed_downloads(fetch_live(cfg, cache)):
            typer.echo(message, err=True)
            raise typer.Exit(code=1)
    return cfg, load(cfg, cache, now), now


@report_app.command("docs")
def report_docs() -> None:
    """README findings and docs/RESEARCH_NOTE.md (+ figures)."""
    from wsl.report.docs import write_all

    for p in write_all():
        typer.echo(f"wrote {p}")


@live_app.command("run")
def live_run(
    download: Annotated[bool, typer.Option(help="Fetch fresh data first.")] = True,
    days: Annotated[int | None, typer.Option(help="Publish forecasts this many days ahead "
                                             "(default: config).")] = None,
) -> None:
    """Fetch fresh data, score finished decisions, publish due forecasts, update live.json."""
    from wsl.live.export import export_live_json
    from wsl.live.run import forecast_due, score_due, status

    cfg, data, now = _live_data(download)
    for p in score_due(cfg, data, now) + forecast_due(cfg, data, now, days):
        typer.echo(f"wrote {p}")
    export_live_json()
    for line in status(cfg, now):
        typer.echo(line)


@live_app.command("status")
def live_status() -> None:
    """Which decisions have forecasts and scores."""
    from wsl.live.run import status

    for line in status():
        typer.echo(line)


if __name__ == "__main__":
    app()


@rag_app.command("corpus")
def rag_corpus(
    refresh: Annotated[bool, typer.Option(help="Download every page again.")] = False,
    last_date: Annotated[str, typer.Option(help="Last Fed statement date.")] = "2026-10-28",
    repin: Annotated[bool, typer.Option(help="Accept statements whose text changed.")] = False,
) -> None:
    """Statement texts -> data/rag/statements.jsonl (pages cached and hashed)."""
    from wsl.rag import corpus

    statements = corpus.build(refresh=refresh, last_date=last_date, repin=repin)
    typer.echo(f"wrote {corpus.write(statements)} ({len(statements)} statements)")


@rag_app.command("evaluate")
def rag_evaluate(
    split: Annotated[str, typer.Option(help="dev, or test (once, after rag-v1).")] = "dev",
    reason: Annotated[str | None, typer.Option(help="Why a scored test is scored again.")] = None,
) -> None:
    """Score the five retrievers on the fixed questions -> results/rag/<split>.json."""
    from wsl.rag.evaluate import GateError, run

    try:
        typer.echo(f"wrote {run(split, reason)}")
    except GateError as exc:
        typer.echo(f"refused: {exc}", err=True)
        raise typer.Exit(code=1) from exc


@rag_app.command("fixtures")
def rag_fixtures() -> None:
    """Cases shared with the TypeScript twin -> tests/fixtures/rag_cases.json."""
    from wsl.rag.fixtures import write

    typer.echo(f"wrote {write()}")


@rag_app.command("export")
def rag_export() -> None:
    """The Ask view's search files -> web/public/data/ask*.{json,bin}."""
    from wsl.rag.site import export

    for p in export():
        typer.echo(f"wrote {p} ({p.stat().st_size // 1024} KB)")


@rag_app.command("ask")
def rag_ask(
    question: Annotated[str, typer.Argument(help="A question about Fed or BoC decisions.")],
    retriever: Annotated[str, typer.Option(help="bm25, static, transformer, hybrid_static, "
                                                 "hybrid.")] = "hybrid",
    model: Annotated[bool, typer.Option(help="Write the answer with Claude (needs "
                                             "Anthropic credentials); else quote.")] = True,
    bank: Annotated[str | None, typer.Option(help="Only fed or boc statements.")] = None,
) -> None:
    """Answer from the statements, citing them; numbers are checked against the sources."""
    from wsl.rag.answer import ask, default_client, market_text

    a = ask(question, kind=retriever, client=default_client() if model else None, bank=bank)
    typer.echo(f"\n{a.text}\n\n({a.method})\n")
    for i, c in enumerate(a.passages, start=1):
        typer.echo(f"[{i}] {c.header}\n    {c.body[:240]}{'...' if len(c.body) > 240 else ''}")
    if a.market:
        typer.echo(f"\nMarkets after the cited announcement (lab data): {market_text(a.market)}")


@rag_app.command("report")
def rag_report() -> None:
    """docs/RAG.md and the README's Ask the decisions block, from results/rag/."""
    from wsl.rag.report import write

    for p in write():
        typer.echo(f"wrote {p}")


@stance_app.command("dev")
def stance_dev() -> None:
    """Every choice on the development split; saves the selected adapter."""
    from wsl.stance.study import run_dev

    run_dev(typer.echo)


@stance_app.command("evaluate")
def stance_evaluate(split: Annotated[str, typer.Option(help="Only 'test'.")] = "test") -> None:
    """Score the test split once (needs the stance-v1 tag in history and no earlier score)."""
    from wsl.stance.study import run_test

    if split != "test":
        raise typer.BadParameter("development scores come from `wsl stance dev`")
    run_test(typer.echo)


@stance_app.command("external")
def stance_external() -> None:
    """The out-of-domain check: Bank of Canada statements against the next decision."""
    from wsl.stance.external import run

    run(typer.echo)


@stance_app.command("report")
def stance_report() -> None:
    """docs/STANCE.md and the README block, from results/stance/."""
    from wsl.stance.report import write

    for p in write():
        typer.echo(f"wrote {p}")
