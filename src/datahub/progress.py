"""Progress events shared by the command line and full-screen app."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from .catalog import fmt_size


@dataclass(frozen=True)
class PullProgress:
    message: str
    completed: float | None = None
    total: float | None = None
    unit: str = ""
    elapsed: float = 0
    stage: str = "transfer"
    initial: float = 0

    @property
    def detail(self) -> str:
        if self.completed is None or self.unit == "%":
            return ""
        if self.unit == "B":
            transferred = fmt_size(int(self.completed))
            if self.total is not None:
                transferred += f" / {fmt_size(int(self.total))}"
            rate = (self.completed - self.initial) / self.elapsed if self.elapsed > 0 else 0
            if rate:
                transferred += f" · {fmt_size(int(rate))}/s"
                if self.total is not None and self.completed < self.total:
                    seconds = round((self.total - self.completed) / rate)
                    minutes, seconds = divmod(seconds, 60)
                    hours, minutes = divmod(minutes, 60)
                    eta = f"{hours:d}:{minutes:02d}:{seconds:02d}" if hours else f"{minutes:d}:{seconds:02d}"
                    transferred += f" · ETA {eta}"
            return transferred
        count = f"{int(self.completed)}"
        if self.total is not None:
            count += f" / {int(self.total)}"
        return f"{count} {self.unit}".rstrip()


ProgressCallback = Callable[[PullProgress], None]
