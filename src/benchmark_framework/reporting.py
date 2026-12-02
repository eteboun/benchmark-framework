import json
from collections.abc import Callable, Mapping
from html import escape
from pathlib import Path
from typing import Any
from urllib.parse import quote


def _report_value(value: Any) -> str:
    if isinstance(value, str):
        return escape(value)
    return escape(json.dumps(value, ensure_ascii=False, indent=2))


def _flatten_settings(settings: dict, prefix: tuple[str, ...] = ()):
    for name, value in settings.items():
        path = (*prefix, name)
        if isinstance(value, dict) and value:
            yield from _flatten_settings(value, path)
        else:
            yield path, value


def render_experiment_report(
    *,
    title: str,
    methodology: str,
    runs: list[tuple[Path, dict, dict]],
    metrics: Mapping[str, Callable[[dict], Any]],
) -> str:
    runs = [(folder, dict(_flatten_settings(settings)), result) for folder, settings, result in runs]
    settings_paths = sorted({path for _, settings, _ in runs for path in settings})
    changing_paths = [
        path for path in settings_paths
        if len({
            json.dumps(settings[path], sort_keys=True) if path in settings else ""
            for _, settings, _ in runs
        }) > 1
    ]
    titles = ["Run", *(".".join(path) for path in changing_paths), *metrics]
    headers = "".join(f'<th scope="col">{escape(title)}</th>' for title in titles)
    rows = []
    for folder, settings, result in runs:
        run_label = escape(folder.name)
        if (folder / "report.html").is_file():
            link = f"benchmarks/{quote(folder.name, safe='')}/report.html"
            run_label = f'<a href="{link}">{run_label}</a>'
        cells = [f"<td>{run_label}</td>"]
        cells.extend(
            f"<td>{_report_value(settings[path]) if path in settings else '—'}</td>"
            for path in changing_paths
        )
        for metric_title, extract in metrics.items():
            try:
                value = _report_value(extract(result))
            except Exception as error:
                raise ValueError(f"Cannot compute metric {metric_title!r} for run {folder.name!r}: {error}") from error
            cells.append(f"<td>{value}</td>")
        rows.append(f"<tr>{''.join(cells)}</tr>")
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{escape(title)}</title>
<style>
  body {{ margin: 0; background: #f3f5fa; color: #17243a; font: 16px/1.55 system-ui, sans-serif; }}
  main {{ max-width: 75rem; margin: auto; padding: clamp(1rem, 4vw, 3rem); }}
  h1 {{ line-height: 1.15; margin: 0 0 .75rem; }}
  p {{ white-space: pre-wrap; }}
  .table-wrap {{ overflow-x: auto; border: 1px solid #dce3ef; border-radius: .75rem; }}
  table {{ border-collapse: collapse; width: 100%; background: #fff; font-variant-numeric: tabular-nums; }}
  th, td {{ text-align: left; padding: .65rem .85rem; border-bottom: 1px solid #dce3ef; }}
  th {{ background: #192b47; color: #fff; }}
  td {{ white-space: pre-wrap; overflow-wrap: anywhere; }}
  tbody tr:last-child td {{ border-bottom: 0; }}
  a {{ color: #254c81; }}
</style>
</head>
<body>
<main>
  <h1>{escape(title)}</h1>
  <p>{escape(methodology)}</p>
  <div class="table-wrap">
<table><thead><tr>{headers}</tr></thead><tbody>{"".join(rows)}</tbody></table>
  </div>
</main>
</body>
</html>
"""
