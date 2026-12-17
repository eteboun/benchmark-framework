# Benchmark Framework

A small Python library for grouping benchmark runs into experiments, validating their data against JSON contracts, and comparing results in HTML reports. Your code runs the benchmark and passes its results to the framework as a `BenchmarkRun`.

## Installation

Requires Python 3.12 or later. Run these commands from the repository root in PowerShell.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e .
```

## Basic usage

`Experiment.create()` saves experiment metadata and contract schemas. `add_benchmark()` validates and saves a run’s configuration and results. `write_report()` compares the runs in an experiment.

```python
from dataclasses import dataclass

from benchmark_framework.benchmark import BenchmarkConfig, BenchmarkResult, BenchmarkRun
from benchmark_framework.experiment import Experiment


@dataclass
class LatencySettings:
    batch_size: int


@dataclass
class LatencyMeasurement:
    latency_ms: float


experiment = Experiment.create(
    "experiments/latency",
    title="Latency comparison",
    methodology="Compare two batch sizes on the same workload.",
    settings_contract=LatencySettings,
    record_contract=LatencyMeasurement,
)

for title, batch_size, latency_ms in [("baseline", 8, 20), ("candidate", 16, 15)]:
    run = BenchmarkRun(
        config=BenchmarkConfig(
            benchmark="latency",
            short_title=title,
            settings={"batch_size": batch_size},
        ),
        result=BenchmarkResult(records=[{"latency_ms": latency_ms}]),
    )
    experiment.add_benchmark(run)

report_path = experiment.write_report(
    metrics={"Latency (ms)": lambda result: result["records"][0]["latency_ms"]},
)
print(report_path)
```

Contracts can be standard dataclasses or Pydantic v2 model classes. The settings contract applies to `BenchmarkConfig.settings`, and the record contract applies to each entry in `BenchmarkResult.records`. The framework adds `run_id` and `schema_version` to the saved run files after validation. Each metric function receives a run’s result data and returns its column value. The experiment summary also adds columns for `settings` fields that vary across runs.

Experiment titles and methodologies must be strings. Loading an experiment requires `contracts/settings.json` and `contracts/record.json`. Older experiments with full-document contract files require manual migration before loading.

For a detailed run report, pass a `report_renderer` to `Experiment.create()` or `Experiment.load()`. The function receives the validated configuration and result dictionaries and returns HTML. To add runs to an existing experiment, reopen it with `Experiment.load()` and supply its contract classes.

## Checkpointing long runs

Use `start_benchmark()` and `update_benchmark()` to save partial results as a benchmark runs. The initial result has empty `records` and `tables` lists. Pass only new records to each update. The framework validates each record against the record contract and appends it to `records.jsonl` without rewriting previous records.

```python
run_id = experiment.start_benchmark(config)
experiment.update_benchmark(run_id, records=new_measurements)
experiment.finish_benchmark(run_id, tables=summary_tables)
```

Keep the run ID to resume writing checkpoints after an interruption. Provide any summary tables when calling `finish_benchmark()`. It merges the journal into `result.json`, validates the final result, and generates the optional run report. Once the run is complete, the journal is removed. Use `add_benchmark()` when the result is already complete.

## Experiment artifacts

Use `add_artifact_file()` to copy a completed log or another local file into the experiment's `artifacts/` directory. The method preserves the filename, returns the destination path, and raises `FileExistsError` if the name is already in use.

```python
artifact_path = experiment.add_artifact_file("gpu_log.csv")
```

Use `get_artifact()` to look up a saved artifact by filename. It returns a `Path`, raises `FileNotFoundError` if the file is missing, and raises `ValueError` for names that include a directory or drive.

```python
gpu_log = experiment.get_artifact("gpu_log.csv")
```

## Benchmark run structure

The dataclass fields and defaults are shown below.

```python
from dataclasses import dataclass, field
from datetime import datetime, timezone

from benchmark_framework.benchmark import JsonValue


@dataclass(frozen=True)
class BenchmarkConfig:
    benchmark: str
    short_title: str
    note: str = ""
    settings: dict[str, JsonValue] = field(default_factory=dict)
    git: dict[str, JsonValue] = field(default_factory=dict)
    environment: dict[str, JsonValue] = field(default_factory=dict)
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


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
```

| Class | Field | Purpose |
| --- | --- | --- |
| `BenchmarkRun` | `config` | Configuration for this run. |
| | `result` | Measurements and tables produced by the run. |
| `BenchmarkConfig` | `benchmark` | Benchmark name, such as `latency`. |
| | `short_title` | Lowercase slug for this run. It forms the directory name with `timestamp`. |
| | `note` | Free-text context about the run. |
| | `settings` | Benchmark parameters, such as batch size. Varying values appear in the experiment summary. |
| | `git` | Optional source revision details, such as a commit hash. |
| | `environment` | Optional execution details, such as hardware or runtime versions. |
| | `timestamp` | ISO 8601 string normalized to UTC. Defaults to the current time. |
| `BenchmarkResult` | `tables` | Named tables of measurements or summary values. |
| | `records` | Structured observations, typically one dictionary per sample or task. |
| `ResultTable` | `title` | Human-readable table name. |
| | `columns` | Column labels in display order. |
| | `rows` | Cell values in the same order as the column labels. |

## Examples

**Simulated LoRA sweep.** Saves four rank and alpha combinations using fixed test data. It runs without TRL or PEFT.

```powershell
.\.venv\Scripts\python.exe -m examples.lora_sweep experiments/lora-sweep
```

The experiment summary is written to `experiments/lora-sweep/report.html`. Use a new output directory for each sweep.

## Output layout

```text
<experiment>/
  config.json
  contracts/
    settings.json
    record.json
  artifacts/                # When an artifact is added
    gpu_log.csv
  benchmarks/
    <short_title>_<timestamp>/
      config.json
      result.json
      records.jsonl         # After the first update, until the run is completed
      report.html           # When a renderer is supplied
  report.html               # After calling write_report()
```

## Tests

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

The integration tests create runs and reports in temporary directories.
