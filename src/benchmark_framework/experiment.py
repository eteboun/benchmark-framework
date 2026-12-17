import json
import re
from shutil import copyfile
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import MISSING, asdict, dataclass, fields, is_dataclass
from datetime import datetime, timezone
from pathlib import Path
from types import UnionType
from typing import Annotated, Any, Literal, TypeAliasType, Union, get_args, get_origin, get_type_hints
from urllib.parse import unquote
from uuid import uuid4

from jsonschema import Draft202012Validator, ValidationError

from .benchmark import SCHEMA_VERSION, BenchmarkConfig, BenchmarkResult, BenchmarkRun, ResultTable
from .reporting import render_experiment_report

_RUN_METADATA_FIELDS = ("schema_version", "run_id")
_IN_PROGRESS = ".in-progress"
_RECORDS_JOURNAL = "records.jsonl"
_RUN_ID_PATTERN = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*_[0-9]{8}-[0-9]{6}-[0-9]{6}Z")


@contextmanager
def _staging_dir(parent: Path) -> Iterator[Path]:
    """Stage output on the same filesystem with the destination's inherited permissions."""
    directory = parent / f".staging-{uuid4().hex}"
    directory.mkdir()
    try:
        yield directory

    finally:
        if directory.exists():
            for staged_file in directory.iterdir():
                staged_file.unlink()
            directory.rmdir()


def _replace_text(path: Path, content: str) -> None:
    with _staging_dir(path.parent) as directory:
        staged = directory / path.name
        staged.write_text(content, encoding="utf-8")
        staged.replace(path)


def _read_payload(path: Path) -> dict:
    payload = json.loads(path.read_text(encoding="utf-8"))
    for field in _RUN_METADATA_FIELDS:
        payload.pop(field, None)
    return payload


def _encode_run_document(payload: dict, run_id: str) -> str:
    document = {
        **payload,
        "schema_version": SCHEMA_VERSION,
        "run_id": run_id
    }

    return json.dumps(
        document,
        ensure_ascii=False,
        indent=2,
        allow_nan=False
    ) + "\n"


def _resolve_local_schema(schema: dict, node: dict) -> dict:
    visited = set()
    while "$ref" in node:
        reference = node["$ref"]
        if not reference.startswith("#/") or reference in visited:
            raise ValueError(f"Unsupported record schema reference: {reference}")

        visited.add(reference)
        node = schema
        for part in unquote(reference[2:]).split("/"):
            node = node[part.replace("~1", "/").replace("~0", "~")]
    return node


def _encode_records(records: list, schema: dict) -> bytes:
    if not records:
        return b""
    root = _resolve_local_schema(schema, schema)
    records_property = root.get("properties", {}).get("records")
    if not isinstance(records_property, dict):
        raise ValueError("The result contract must define a records array with an items schema")
    records_schema = _resolve_local_schema(schema, records_property)
    if "items" not in records_schema:
        raise ValueError("The result contract must define a records array with an items schema")
    validator = Draft202012Validator(schema).evolve(schema=records_schema["items"])
    lines = []
    for index, record in enumerate(records):
        try:
            encoded = json.dumps(record, ensure_ascii=False, allow_nan=False)
            document = json.loads(encoded)
            if not isinstance(document, dict):
                raise ValueError("Expected a JSON object")
            validator.validate(document)
        except ValidationError as error:
            field_path = error.json_path.removeprefix("$")
            raise ValueError(f"Invalid records[{index}]{field_path}: {error.message}") from error
        except (TypeError, ValueError) as error:
            raise ValueError(f"Invalid records[{index}]: {error}") from error
        lines.append(encoded + "\n")
    return "".join(lines).encode("utf-8")


def _append_records(path: Path, encoded: bytes) -> None:
    if not encoded:
        return
    with path.open("a+b") as journal:
        end = journal.seek(0, 2)
        while end:
            start = max(0, end - 4096)
            journal.seek(start)
            chunk = journal.read(end - start)
            newline = chunk.rfind(b"\n")
            if newline != -1:
                end = start + newline + 1
                break
            end = start
        # An interrupted write can leave a partial final line.
        journal.truncate(end)
        journal.write(encoded)


def _journal_records(path: Path) -> Iterator[dict]:
    if path.is_file():
        with path.open("rb") as journal:
            for line in journal:
                if line.endswith(b"\n"):
                    yield json.loads(line)

def _validate_json(
        encoded: str,
        schema: dict,
        contract: type,
        filename: str
) -> dict:
    try:
        document = json.loads(encoded)
        if not isinstance(document, dict):
            raise ValueError("Expected a JSON object")

        validator = Draft202012Validator(schema)
        validator.validate(document)

        model_validate_json = getattr(contract, "model_validate_json", None)
        if callable(model_validate_json):
            model_validate_json(encoded, strict=True)

    except ValidationError as error:
        raise ValueError(
            f"Invalid {filename} at {error.json_path}: {error.message}"
        ) from error

    except (TypeError, ValueError) as error:
        raise ValueError(
            f"Invalid {filename}: {error}"
        ) from error

    return document


def _validate_payload(
        document: dict,
        schema: dict,
        contract: type,
        filename: str
) -> dict:
    try:
        for field in _RUN_METADATA_FIELDS:
            if field in document:
                raise ValueError(f"{field} is reserved for benchmark metadata")

        encoded = json.dumps(
            document, ensure_ascii=False, indent=2, allow_nan=False
        ) + "\n"

    except (TypeError, ValueError) as error:
        raise ValueError(f"Invalid {filename}: {error}") from error

    return _validate_json(encoded, schema, contract, filename)


def _run_id(config: BenchmarkConfig) -> str:
    timestamp = datetime.fromisoformat(config.timestamp)
    return f"{config.short_title}_{timestamp.year:04d}{timestamp:%m%d-%H%M%S-%f}Z"


def _contract_schema(contract: type) -> dict:
    model_json_schema = getattr(contract, "model_json_schema", None)
    if callable(model_json_schema):
        return model_json_schema(mode="validation")

    if not is_dataclass(contract):
        raise TypeError(
            "Expected a dataclass or Pydantic v2 model class"
        )

    definitions = {}
    references = {}
    json_types = {
        type(None): "null", bool: "boolean", int: "integer", float: "number",
        str: "string", list: "array", dict: "object",
    }

    def schema_for(annotation: Any) -> dict:
        if isinstance(annotation, TypeAliasType) or is_dataclass(annotation):
            if annotation not in references:
                name = f"{annotation.__name__}_{len(references)}"
                references[annotation] = name
                if isinstance(annotation, TypeAliasType):
                    definition = schema_for(annotation.__value__)
                else:
                    hints = get_type_hints(annotation)
                    model_fields = fields(annotation)
                    definition = {
                        "type": "object",
                        "properties": {field.name: schema_for(hints[field.name]) for field in model_fields},
                        "required": [
                            field.name for field in model_fields
                            if field.default is MISSING and field.default_factory is MISSING
                        ],
                        "additionalProperties": False,
                    }
                definitions[name] = definition
            return {"$ref": f"#/$defs/{references[annotation]}"}

        origin = get_origin(annotation)
        args = get_args(annotation)
        if annotation is Any:
            return {}
        if origin is Annotated:
            return schema_for(args[0])
        if origin in (Union, UnionType):
            return {"anyOf": [schema_for(option) for option in args]}
        if origin is Literal:
            return {"enum": list(args)}
        if origin is list:
            return {"type": "array", "items": schema_for(args[0])}
        if origin is dict:
            return {
                "type": "object",
                "propertyNames": schema_for(args[0]),
                "additionalProperties": schema_for(args[1]),
            }
        if annotation in json_types:
            return {"type": json_types[annotation]}
        raise TypeError(f"Cannot export a JSON schema for {annotation}")

    root = schema_for(contract)
    return {"$schema": "https://json-schema.org/draft/2020-12/schema", **root, "$defs": definitions}


@dataclass(frozen=True, init=False)
class Experiment:
    """An experiment and its model classes for complete benchmark documents."""

    folder_path: Path
    title: str
    methodology: str
    timestamp: datetime
    config_contract: type
    result_contract: type
    report_renderer: Callable[[dict, dict], str] | None

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        raise TypeError("Use Experiment.create() or Experiment.load()")

    @classmethod
    def _new(
        cls,
        folder_path: str | Path,
        title: str,
        methodology: str,
        *,
        config_contract: type,
        result_contract: type,
        report_renderer: Callable[[dict, dict], str] | None = None,
        timestamp: datetime | None = None,
    ) -> "Experiment":
        if folder_path == "":
            raise ValueError("The experiment folder path cannot be empty")
        if timestamp is None:
            timestamp = datetime.now(timezone.utc)
        elif timestamp.utcoffset() is None:
            raise ValueError("timestamp must include a timezone")
        experiment = object.__new__(cls)
        object.__setattr__(experiment, "folder_path", Path(folder_path).absolute())
        object.__setattr__(experiment, "title", title)
        object.__setattr__(experiment, "methodology", methodology)
        object.__setattr__(experiment, "timestamp", timestamp.astimezone(timezone.utc))
        object.__setattr__(experiment, "config_contract", config_contract)
        object.__setattr__(experiment, "result_contract", result_contract)
        object.__setattr__(experiment, "report_renderer", report_renderer)
        return experiment

    @property
    def benchmarks_dir(self) -> Path:
        return self.folder_path / "benchmarks"

    def save(self) -> Path:
        """Save the experiment metadata and contract schemas."""
        return self._save()

    @classmethod
    def create(
        cls,
        folder_path: str | Path,
        title: str,
        methodology: str,
        *,
        config_contract: type,
        result_contract: type,
        report_renderer: Callable[[dict, dict], str] | None = None,
        timestamp: datetime | None = None,
    ) -> "Experiment":
        """Create and save an experiment before adding runs."""
        experiment = cls._new(
            folder_path,
            title,
            methodology,
            config_contract=config_contract,
            result_contract=result_contract,
            report_renderer=report_renderer,
            timestamp=timestamp,
        )
        experiment._save()
        return experiment

    @staticmethod
    def _validate_experiment_folder(path: Path) -> None:
        for relative_path in ("config.json", "contracts/config.json", "contracts/result.json"):
            required_file = path / relative_path
            if not required_file.is_file():
                raise FileNotFoundError(f"Experiment file is missing: {required_file}")

    @classmethod
    def load(
        cls,
        folder_path: str | Path,
        *,
        config_contract: type,
        result_contract: type,
        report_renderer: Callable[[dict, dict], str] | None = None,
    ) -> "Experiment":
        """Open a saved experiment with the supplied contract classes."""
        if folder_path == "":
            raise ValueError("The experiment folder path cannot be empty")

        path = Path(folder_path).absolute()
        cls._validate_experiment_folder(path)
        config_path = path / "config.json"

        try:
            config = json.loads(config_path.read_text(encoding="utf-8"))
            if not isinstance(config, dict):
                raise ValueError("Expected a JSON object")

            version = config.get("schema_version")
            if type(version) is not int or version != SCHEMA_VERSION:
                raise ValueError(f"Unsupported schema_version {version!r}")

            title, methodology = config["title"], config["methodology"]
            if not isinstance(title, str) or not isinstance(methodology, str):
                raise ValueError("title and methodology must be strings")

            experiment = cls._new(
                path,
                title,
                methodology,
                config_contract=config_contract,
                result_contract=result_contract,
                report_renderer=report_renderer,
                timestamp=datetime.fromisoformat(config["timestamp"]),
            )

        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(
                f"Invalid experiment metadata at {config_path}: {error}"
            ) from error

        for filename, contract in (
                ("config.json", config_contract), ("result.json", result_contract)
        ):
            schema_path = path / "contracts" / filename
            try:
                saved_schema = json.loads(schema_path.read_text(encoding="utf-8"))
                if saved_schema != _contract_schema(contract):
                    raise ValueError("Supplied contract does not match the saved schema")

            except (TypeError, ValueError) as error:
                raise ValueError(
                    f"Invalid experiment contract at {schema_path}: {error}"
                ) from error

        return experiment

    def _save(self) -> Path:
        documents = {
            self.folder_path / "contracts" / "config.json": _contract_schema(self.config_contract),
            self.folder_path / "contracts" / "result.json": _contract_schema(self.result_contract),
            self.folder_path / "config.json": {
                "schema_version": SCHEMA_VERSION,
                "title": self.title,
                "methodology": self.methodology,
                "timestamp": self.timestamp.isoformat(),
            },
        }

        missing = {}
        for path, document in documents.items():
            if not path.exists():
                missing[path] = document
            elif json.loads(path.read_text(encoding="utf-8")) != document:
                raise FileExistsError(f"Different experiment metadata already exists at {path}")

        encoded = {
            path: json.dumps(document, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
            for path, document in missing.items()
        }

        for path, content in encoded.items():
            path.parent.mkdir(parents=True, exist_ok=True)
            with _staging_dir(path.parent) as directory:
                staged = directory / path.name
                staged.write_text(content, encoding="utf-8")
                staged.replace(path)

        return self.folder_path

    def add_benchmark(self, run: BenchmarkRun) -> Path:
        """Validate and publish a completed run, returning its directory."""
        return self._publish_benchmark(run, in_progress=False)

    def add_artifact_file(self, source: str | Path) -> Path:
        """Copy a file into this experiment's artifacts directory."""
        self._validate_experiment_folder(self.folder_path)
        source_path = Path(source)
        if not source_path.is_file():
            raise FileNotFoundError(
                f"Artifact source is not a file: {source_path}"
            )

        destination = self.folder_path / "artifacts" / source_path.name
        if destination.exists() or destination.is_symlink():
            raise FileExistsError(
                f"Artifact already exists at {destination}"
            )

        destination.parent.mkdir(exist_ok=True)
        with _staging_dir(destination.parent) as directory:
            staged = directory / destination.name
            copyfile(source_path, staged)
            staged.rename(destination)

        return destination

    def get_artifact(self, name: str) -> Path:
        """Return the path to a saved experiment artifact."""
        if name in ("", ".", "..") or "/" in name or "\\" in name or Path(name).anchor:
            raise ValueError(f"Expected an artifact filename: {name!r}")

        path = self.folder_path / "artifacts" / name
        if not path.is_file():
            raise FileNotFoundError(f"Artifact not found: {path}")

        return path

    def start_benchmark(
            self,
            config: BenchmarkConfig,
            initial_result: BenchmarkResult
    ) -> str:
        """Save a valid initial result and return the ID for subsequent updates."""
        if initial_result.tables:
            raise ValueError("Provide tables when finishing the benchmark")

        return self._publish_benchmark(
            BenchmarkRun(config, initial_result),
            in_progress=True
        ).name

    def _publish_benchmark(self, run: BenchmarkRun, *, in_progress: bool) -> Path:
        self._validate_experiment_folder(self.folder_path)

        config = run.config
        run_id = _run_id(config)
        config_schema = _contract_schema(self.config_contract)
        result_schema = _contract_schema(self.result_contract)
        config_data = _validate_payload(
            asdict(config), config_schema, self.config_contract, "config.json"
        )
        result_data = _validate_payload(asdict(run.result), result_schema, self.result_contract, "result.json")
        config_json = _encode_run_document(config_data, run_id)
        result_json = _encode_run_document(result_data, run_id)

        run_dir = self.benchmarks_dir / run_id
        if run_dir.exists():
            raise FileExistsError(f"Benchmark already exists at {run_dir}")

        report = self.report_renderer(
            config_data, result_data
        ) if not in_progress and self.report_renderer is not None else None

        self.benchmarks_dir.mkdir(parents=True, exist_ok=True)
        with _staging_dir(self.benchmarks_dir) as staged:
            (staged / "config.json").write_text(config_json, encoding="utf-8")
            (staged / "result.json").write_text(result_json, encoding="utf-8")
            if in_progress:
                (staged / _IN_PROGRESS).write_text(str(len(result_data["records"])), encoding="utf-8")

            if report is not None:
                (staged / "report.html").write_text(report, encoding="utf-8")

            staged.rename(run_dir)
        return run_dir

    def _active_benchmark_dir(self, run_id: str) -> Path:
        self._validate_experiment_folder(self.folder_path)
        if not _RUN_ID_PATTERN.fullmatch(run_id):
            raise ValueError(f"Invalid benchmark run ID: {run_id!r}")

        run_dir = self.benchmarks_dir / run_id
        if not run_dir.is_dir():
            raise FileNotFoundError(f"Benchmark does not exist at {run_dir}")

        if not (run_dir / _IN_PROGRESS).is_file():
            raise ValueError(f"Benchmark is already complete: {run_id}")

        return run_dir

    def update_benchmark(self, run_id: str, result: BenchmarkResult) -> None:
        """Validate new records and append them to the run's JSONL journal."""
        run_dir = self._active_benchmark_dir(run_id)
        if result.tables:
            raise ValueError("Provide tables when finishing the benchmark")

        encoded = _encode_records(result.records, _contract_schema(self.result_contract))
        _append_records(run_dir / _RECORDS_JOURNAL, encoded)

    def finish_benchmark(self, run_id: str, *, tables: list[ResultTable] | None = None) -> Path:
        """Save final tables, publish the optional report, and complete the run."""
        run_dir = self._active_benchmark_dir(run_id)
        config = _read_payload(run_dir / "config.json")
        result_path = run_dir / "result.json"
        result = _read_payload(result_path)
        marker = run_dir / _IN_PROGRESS
        initial_count = marker.read_text(encoding="utf-8")
        if not initial_count:
            # Runs started before journaling already have their checkpoints in result.json.
            initial_count = str(len(result["records"]))
            _replace_text(marker, initial_count)
        journal_path = run_dir / _RECORDS_JOURNAL
        result["records"] = result["records"][:int(initial_count)]
        result["records"].extend(_journal_records(journal_path))

        if tables is not None:
            result["tables"] = [asdict(table) for table in tables]
        result = _validate_payload(
            result, _contract_schema(self.result_contract), self.result_contract, "result.json"
        )
        encoded = _encode_run_document(result, run_id)

        if self.report_renderer is not None:
            _replace_text(
                run_dir / "report.html",
                self.report_renderer(config, result)
            )

        _replace_text(result_path, encoded)
        marker.unlink()
        journal_path.unlink(missing_ok=True)
        return run_dir

    def write_report(self, *, metrics: Mapping[str, Callable[[dict], Any]]) -> Path:
        """Write the experiment comparison report from saved runs."""
        runs = []
        if self.benchmarks_dir.is_dir():
            for folder in sorted(self.benchmarks_dir.iterdir()):
                config_path = folder / "config.json"
                result_path = folder / "result.json"
                if (
                    folder.name.startswith(".staging-")
                    or not folder.is_dir()
                    or (folder / _IN_PROGRESS).exists()
                    or not config_path.is_file()
                    or not result_path.is_file()
                ):
                    continue
                config = _read_payload(config_path)
                result = _read_payload(result_path)
                runs.append((folder, config["settings"], result))

        if not runs:
            raise ValueError("No saved benchmarks to report")

        report = render_experiment_report(
            title=self.title,
            methodology=self.methodology,
            runs=runs,
            metrics=metrics,
        )

        path = self.folder_path / "report.html"
        _replace_text(path, report)
        return path
