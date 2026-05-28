"""Terminal UI for the DPR discovery pipeline (standard print/tqdm or Rich live display)."""

from __future__ import annotations

import textwrap
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Iterator, List, Optional, Protocol, runtime_checkable

_ui: Optional["ConsoleUI"] = None


@runtime_checkable
class ConsoleUI(Protocol):
    silent: bool
    rich_cli: bool

    def log(self, msg: str, silent: bool = False) -> None: ...
    def session(self) -> Iterator["ConsoleUI"]: ...
    def set_phase(self, phase: str) -> None: ...
    def configure_queries(self, total: int) -> None: ...
    def begin_query(
        self, index: int, query_id: str, query_text: str, budget_total: int
    ) -> None: ...
    def finish_query(self) -> None: ...
    def complete_budget_step(self, step: int) -> None: ...
    def set_budget_step(self, step: int, detail: str = "") -> None: ...
    def set_cluster(self, cluster_id: str, description: str, meta: str = "") -> None: ...
    def set_sub_question(self, sub_question: str) -> None: ...
    def set_status(self, status: str) -> None: ...


def init_ui(*, silent: bool = False, rich_cli: bool = False) -> ConsoleUI:
    global _ui
    if rich_cli and not silent:
        _ui = RichConsoleUI(silent=silent)
    else:
        _ui = StandardConsoleUI(silent=silent)
    return _ui


def get_ui() -> ConsoleUI:
    return _ui if _ui is not None else StandardConsoleUI(silent=True)


def log(msg: str, silent: bool = False) -> None:
    get_ui().log(msg, silent=silent)


class StandardConsoleUI:
    """Plain print logging and tqdm progress (used by default)."""

    rich_cli = False

    def __init__(self, silent: bool = False) -> None:
        self.silent = silent

    @contextmanager
    def session(self) -> Iterator["StandardConsoleUI"]:
        yield self

    def log(self, msg: str, silent: bool = False) -> None:
        if silent or self.silent:
            return
        print(msg)

    def set_phase(self, phase: str) -> None:
        pass

    def configure_queries(self, total: int) -> None:
        pass

    def begin_query(
        self,
        index: int,
        query_id: str,
        query_text: str,
        budget_total: int,
    ) -> None:
        if self.silent:
            return
        preview = query_text if len(query_text) <= 120 else query_text[:120] + "..."
        print(f"\n=== Query {query_id} ===\n{preview}")

    def finish_query(self) -> None:
        pass

    def complete_budget_step(self, step: int) -> None:
        pass

    def set_budget_step(self, step: int, detail: str = "") -> None:
        pass

    def set_cluster(self, cluster_id: str, description: str, meta: str = "") -> None:
        pass

    def set_sub_question(self, sub_question: str) -> None:
        pass

    def set_status(self, status: str) -> None:
        pass


@dataclass
class _ViewState:
    phase: str = "Starting"
    query_index: int = 0
    query_total: int = 0
    query_id: str = ""
    query_text: str = ""
    budget_current: int = 0
    budget_total: int = 0
    cluster_id: str = ""
    cluster_desc: str = ""
    cluster_meta: str = ""
    sub_question: str = ""
    status: str = ""
    messages: List[str] = field(default_factory=list)


class RichConsoleUI:
    """Live dashboard: dual progress bars + current-iteration panel + recent log lines."""

    rich_cli = True
    _MAX_MESSAGES = 10
    _WRAP = 78

    def __init__(self, silent: bool = False) -> None:
        from rich.console import Group
        from rich.live import Live
        from rich.panel import Panel
        from rich.progress import BarColumn, Progress, TaskProgressColumn, TextColumn
        from rich.rule import Rule
        from rich.text import Text

        self._rich_group = Group
        self._rich_live = Live
        self._rich_panel = Panel
        self._rich_progress = Progress
        self._rich_bar = BarColumn
        self._rich_task_col = TaskProgressColumn
        self._rich_text_col = TextColumn
        self._rich_rule = Rule
        self._rich_text = Text

        self.silent = silent
        self._state = _ViewState()
        self._live: Optional[Live] = None
        self._progress = self._new_progress()
        self._query_task: Optional[int] = None
        self._budget_task: Optional[int] = None

    def _new_progress(self):
        return self._rich_progress(
            self._rich_text_col("[bold]{task.description}"),
            self._rich_bar(bar_width=36),
            self._rich_task_col(),
            self._rich_text_col("•"),
            self._rich_text_col("{task.fields[detail]}", style="dim"),
            expand=True,
        )

    @contextmanager
    def session(self) -> Iterator["RichConsoleUI"]:
        if self.silent:
            yield self
            return
        with self._rich_live(
            self._render(),
            refresh_per_second=8,
            transient=False,
        ) as live:
            self._live = live
            try:
                yield self
            finally:
                self._live = None

    def _refresh(self) -> None:
        if self._live is not None:
            self._live.update(self._render())

    def _truncate(self, text: str, max_len: int = 72) -> str:
        text = " ".join((text or "").split())
        if len(text) <= max_len:
            return text
        return text[: max_len - 1] + "…"

    def _wrap_block(self, label: str, value: str, indent: str = "  ") -> str:
        if not value:
            return ""
        prefix = f"{indent}{label}: "
        lines = textwrap.wrap(
            value,
            width=self._WRAP - len(indent),
            initial_indent=prefix,
            subsequent_indent=indent + " " * (len(label) + 2),
        )
        return "\n".join(lines)

    def log(self, msg: str, silent: bool = False) -> None:
        if silent or self.silent:
            return
        line = " ".join(str(msg).split())
        self._state.messages.append(line)
        self._state.messages = self._state.messages[-self._MAX_MESSAGES :]
        self._refresh()

    def set_phase(self, phase: str) -> None:
        self._state.phase = phase
        self._refresh()

    def configure_queries(self, total: int) -> None:
        if self.silent:
            return
        self._state.query_total = max(total, 0)
        self._progress = self._new_progress()
        self._query_task = self._progress.add_task(
            "Queries",
            total=total or 1,
            detail="",
        )
        self._budget_task = self._progress.add_task(
            "Budget",
            total=1,
            detail="idle",
        )
        self._refresh()

    def begin_query(
        self,
        index: int,
        query_id: str,
        query_text: str,
        budget_total: int,
    ) -> None:
        self._state.query_index = index
        self._state.query_id = query_id
        self._state.query_text = query_text
        self._state.budget_total = budget_total
        self._state.budget_current = 0
        self._state.cluster_id = ""
        self._state.cluster_desc = ""
        self._state.cluster_meta = ""
        self._state.sub_question = ""
        self._state.status = ""
        self._state.phase = f"Query {query_id}"
        if not self.silent and self._query_task is not None:
            self._progress.update(
                self._query_task,
                completed=index - 1,
                description=f"Queries ({index}/{self._state.query_total})",
                detail=self._truncate(query_id, 40),
            )
        if not self.silent and self._budget_task is not None:
            self._progress.update(
                self._budget_task,
                total=max(budget_total, 1),
                completed=0,
                description="Budget",
                detail="starting",
            )
        self.log(f"Query {index}/{self._state.query_total}: {query_id}")
        self._refresh()

    def finish_query(self) -> None:
        if not self.silent and self._query_task is not None:
            self._progress.update(
                self._query_task,
                completed=self._state.query_index,
            )
        self._refresh()

    def complete_budget_step(self, step: int) -> None:
        if not self.silent and self._budget_task is not None:
            self._progress.update(self._budget_task, completed=step)
        self._refresh()

    def set_budget_step(self, step: int, detail: str = "") -> None:
        self._state.budget_current = step
        self._state.phase = f"Iteration {step}/{self._state.budget_total}"
        self._state.cluster_id = ""
        self._state.cluster_desc = ""
        self._state.cluster_meta = ""
        self._state.sub_question = ""
        self._state.status = detail or "selecting cluster"
        if not self.silent and self._budget_task is not None:
            self._progress.update(
                self._budget_task,
                completed=step - 1,
                description=f"Budget ({step}/{self._state.budget_total})",
                detail=self._truncate(detail or "working", 36),
            )
        self._refresh()

    def set_cluster(
        self,
        cluster_id: str,
        description: str,
        meta: str = "",
    ) -> None:
        self._state.cluster_id = cluster_id
        self._state.cluster_desc = description
        self._state.cluster_meta = meta
        self._state.status = "generating sub-questions"
        self._refresh()

    def set_sub_question(self, sub_question: str) -> None:
        self._state.sub_question = sub_question
        self._state.status = "SQL loop"
        self._refresh()

    def set_status(self, status: str) -> None:
        self._state.status = status
        if not self.silent and self._budget_task is not None:
            self._progress.update(
                self._budget_task,
                detail=self._truncate(status, 36),
            )
        self._refresh()

    def _render_iteration_panel(self):
        s = self._state
        lines: List[str] = []
        lines.append(f"Phase     {s.phase}")
        if s.query_id:
            lines.append(f"Query     {s.query_id}")
            qline = self._wrap_block("Text", s.query_text)
            if qline:
                lines.append(qline)
        if s.budget_total:
            lines.append(
                f"Step      {s.budget_current}/{s.budget_total}  ·  {s.status or '—'}"
            )
        if s.cluster_id:
            lines.append(f"Cluster   {s.cluster_id}")
            dline = self._wrap_block("Desc", s.cluster_desc)
            if dline:
                lines.append(dline)
            if s.cluster_meta:
                lines.append(f"          {s.cluster_meta}")
        if s.sub_question:
            sq = self._wrap_block("Sub-Q", s.sub_question)
            if sq:
                lines.append(sq)
        body = "\n".join(lines) if lines else "Waiting…"
        return self._rich_panel(
            body,
            title="Current iteration",
            border_style="cyan",
            padding=(0, 1),
        )

    def _render_messages(self):
        if not self._state.messages:
            return self._rich_text("No messages yet.", style="dim")
        return self._rich_text("\n".join(self._state.messages), style="dim")

    def _render(self):
        header = self._rich_text("DPR Discovery", style="bold white on blue")
        return self._rich_group(
            header,
            self._rich_rule(style="blue"),
            self._progress,
            self._rich_rule(style="dim"),
            self._render_iteration_panel(),
            self._rich_rule(style="dim"),
            self._rich_panel(
                self._render_messages(),
                title="Log",
                border_style="dim",
                padding=(0, 1),
            ),
        )
