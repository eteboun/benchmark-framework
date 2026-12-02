import re
from dataclasses import dataclass, field
from datetime import datetime, timezone

SCHEMA_VERSION = 1
type JsonValue = None | bool | int | float | str | list[JsonValue] | dict[str, JsonValue]


@dataclass(frozen=True)
class BenchmarkConfig:
    benchmark: str
    short_title: str
    note: str = ""
    settings: dict[str, JsonValue] = field(default_factory=dict)
    git: dict[str, JsonValue] = field(default_factory=dict)
    environment: dict[str, JsonValue] = field(default_factory=dict)
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def __post_init__(self) -> None:
        if not re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", self.short_title):
            raise ValueError("short_title must be a lowercase slug")

        try:
            timestamp = datetime.fromisoformat(self.timestamp)
        except (TypeError, ValueError) as error:
            raise ValueError("timestamp must be an ISO 8601 string") from error

        if timestamp.utcoffset() is None:
            raise ValueError("timestamp must include a timezone")

        object.__setattr__(
            self,
            "timestamp",
            timestamp.astimezone(timezone.utc).isoformat()
        )

@dataclass
class ResultTable:
    title: str
    columns: list[str]
    rows: list[list[JsonValue]]

@dataclass
class BenchmarkResult:
    tables: list[ResultTable] = field(default_factory=list)
    records: list[dict[str, JsonValue]] = field(default_factory=list)

@dataclass(frozen=True)
class BenchmarkRun:
    config: BenchmarkConfig
    result: BenchmarkResult
