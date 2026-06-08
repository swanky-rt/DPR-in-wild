"""Progress reporting for metrics computation (inline UI or standalone Rich/tqdm)."""

from __future__ import annotations

from contextlib import contextmanager
from typing import Dict, Iterator, Optional, Protocol, runtime_checkable

from src.cli_ui import get_ui


@runtime_checkable
class MetricsReporter(Protocol):
    def step_start(self, step: int, total: int, detail: str = "") -> None: ...

    def step_detail(self, detail: str) -> None: ...

    def step_done(self, step: int) -> None: ...

    def finish(self, summary: Optional[Dict[str, object]] = None) -> None: ...


class NullMetricsReporter:
    def step_start(self, step: int, total: int, detail: str = "") -> None:
        del step, total, detail

    def step_detail(self, detail: str) -> None:
        del detail

    def step_done(self, step: int) -> None:
        del step

    def finish(self, summary: Optional[Dict[str, object]] = None) -> None:
        del summary


class UIMetricsReporter:
    """Update the active Rich dashboard status line during inline runs."""

    def __init__(self, total: int) -> None:
        self.total = total
        self._finished = False

    def step_start(self, step: int, total: int, detail: str = "") -> None:
        del total
        text = detail or "computing"
        get_ui().set_status(f"metrics {step}/{self.total}: {text}")

    def step_detail(self, detail: str) -> None:
        if detail:
            get_ui().set_status(f"metrics: {detail}")

    def step_done(self, step: int) -> None:
        del step

    def finish(self, summary: Optional[Dict[str, object]] = None) -> None:
        if self._finished:
            return
        self._finished = True
        if summary:
            get_ui().log(
                f"Metrics: report_score={summary.get('report_score')}, "
                f"findings={summary.get('n_findings_scored')}"
            )
        get_ui().set_status("metrics complete")


class TqdmMetricsReporter:
    def __init__(self, total: int, *, desc: str = "Metrics") -> None:
        from tqdm import tqdm

        self._finished = False
        self._bar = tqdm(total=total, desc=desc, leave=True)

    def step_start(self, step: int, total: int, detail: str = "") -> None:
        del total
        self._bar.n = step - 1
        if detail:
            self._bar.set_postfix_str(detail[:48])
        self._bar.refresh()

    def step_detail(self, detail: str) -> None:
        if detail:
            self._bar.set_postfix_str(detail[:48])
            self._bar.refresh()

    def step_done(self, step: int) -> None:
        self._bar.n = step
        self._bar.refresh()

    def finish(self, summary: Optional[Dict[str, object]] = None) -> None:
        if self._finished:
            return
        self._finished = True
        if summary:
            self._bar.set_postfix_str(
                f"report_score={summary.get('report_score')}",
                refresh=True,
            )
        self._bar.close()


class RichBarMetricsReporter:
    """Standalone Rich progress bar for offline metrics recomputation."""

    def __init__(self, total: int, *, desc: str = "Metrics") -> None:
        from rich.progress import (
            BarColumn,
            Progress,
            SpinnerColumn,
            TaskProgressColumn,
            TextColumn,
        )

        self._finished = False
        self._progress = Progress(
            SpinnerColumn(),
            TextColumn("[bold]{task.description}"),
            BarColumn(),
            TaskProgressColumn(),
            TextColumn("•"),
            TextColumn("{task.fields[detail]}", style="dim"),
            expand=True,
        )
        self._progress.start()
        self._task = self._progress.add_task(desc, total=total, detail="starting")

    def step_start(self, step: int, total: int, detail: str = "") -> None:
        del total
        self._progress.update(
            self._task,
            completed=step - 1,
            detail=(detail or "computing")[:48],
        )

    def step_detail(self, detail: str) -> None:
        if detail:
            self._progress.update(self._task, detail=detail[:48])

    def step_done(self, step: int) -> None:
        self._progress.update(self._task, completed=step)

    def finish(self, summary: Optional[Dict[str, object]] = None) -> None:
        if self._finished:
            return
        self._finished = True
        if summary:
            self._progress.update(
                self._task,
                completed=self._progress.tasks[self._task].total,
                detail=f"report_score={summary.get('report_score')}",
            )
        self._progress.stop()


def make_metrics_reporter(
    budget: int,
    *,
    mode: str = "auto",
    silent: bool = False,
    rich_cli: bool = True,
    desc: str = "Metrics",
) -> MetricsReporter:
    if silent or budget <= 0:
        return NullMetricsReporter()
    ui = get_ui()
    if mode == "ui" or (mode == "auto" and ui.rich_cli):
        return UIMetricsReporter(budget)
    if rich_cli:
        return RichBarMetricsReporter(budget, desc=desc)
    return TqdmMetricsReporter(budget, desc=desc)


@contextmanager
def metrics_reporter(
    budget: int,
    *,
    mode: str = "bar",
    silent: bool = False,
    rich_cli: bool = True,
    desc: str = "Metrics",
) -> Iterator[MetricsReporter]:
    reporter = make_metrics_reporter(
        budget,
        mode=mode,
        silent=silent,
        rich_cli=rich_cli,
        desc=desc,
    )
    try:
        yield reporter
    finally:
        if hasattr(reporter, "_finished") and not reporter._finished:
            reporter.finish()
