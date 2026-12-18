"""Sweep fixed-point polynomial fits and save JSON, CSV, and plain HTML reports.

Configurations run sequentially in one process and one solver thread.
References come from Python math functions; verification is against those
quantized references, not an arbitrary-precision correct-rounding oracle.
"""
from __future__ import annotations

import csv
import contextlib
import itertools
import json
import math
import os
import platform
import shutil
import sys
import time
import traceback
from datetime import datetime, timezone
from html import escape
from pathlib import Path
from random import Random
from statistics import mean, median
from urllib.parse import quote

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

FUNCTIONS = {
    #"sin": (lambda x: math.sin(x), "sin(x)"),
    #"cos": (lambda x: math.cos(x), "cos(x)"),
    "sin_pi_div_2": (lambda x: math.sin(math.pi * x / 2), "sin(pi*x/2), x=[0,1)"),
    "recip": (lambda x: 1 / (x+1),  "1/(x+1), x=[0, 1)"),
    #"log": (lambda x: math.log(x), "log(x), undefined at input zero"),
    #"log1p": (lambda x: math.log1p(x), "log(1+x)"),
    #"sqrt": (lambda x: math.sqrt(x), "sqrt(x)"),
    #"exp": (lambda x: math.exp(x), "exp(x)"),
    #"tanh": (lambda x: math.tanh(x), "tanh(x)"),
    #"atan": (lambda x: math.atan(x), "atan(x)"),
}

# Edit these values to change the nightly sweep; there is intentionally no CLI.
SWEEP = {
    "input_format": ((12, 12), (16, 16), (20, 20)),
    "output_fraction_bits": (14, 20),
    "degree": (3, 5),
    "batch_size": (64, 128),
    "refinement_budget": (10,),
    "coefficient_bits": (16, 20, 24),
    "io_bits": (64,),
    "intermediate_bits": (128,),
}

# Order is shared by CSV and HTML. Missing measurements remain blank.
CONFIG_FIELDS = (
    "function", "input_bits", "input_fraction_bits",
    *(field for field in SWEEP if field != "input_format"),
)
TIME_FRACTION_FIELDS = (
    "oracle_fraction", "solver_fraction", "poly_verification_fraction",
)
METRIC_FIELDS = [
    "output_bits", *TIME_FRACTION_FIELDS, "cpu_seconds", "status",
    "polynomial_count", "mean_fit_iterations", "log", "artifact",
]
FIELDS = ["case_id", *CONFIG_FIELDS, *METRIC_FIELDS]
TABLE_FIELDS = [field for field in FIELDS if field != "function"]


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def inspect_polynomial(polynomial, samples, config):
    from dataclasses import asdict
    from poly.eval_poly import evaluate_integer_polynomial
    from poly.helper import iter_segments

    segments = list(iter_segments(polynomial))
    iterations = [s.fit_iterations for s in segments]

    metrics = dict(
        polynomial_count=len(segments),
        mean_fit_iterations=mean(iterations),
    )
    mismatch = False
    for x, lower, upper in samples:
        actual = evaluate_integer_polynomial(
            polynomial, x, io_bits=config["io_bits"],
            intermediate_bits=config["intermediate_bits"],
        )
        mismatch |= max(lower - actual, actual - upper, 0) != 0
    return metrics, [asdict(segment) for segment in segments], mismatch


def run_case(config, result_path):
    result = dict(config, status="running")
    start, cpu_start = time.perf_counter(), time.process_time()
    timeline_start = start
    timing_key = None
    fit_timings = {"solver_seconds": 0.0}

    def timeline(name, key):
        nonlocal timeline_start, timing_key
        now = time.perf_counter()
        if timing_key:
            result[timing_key] = now - timeline_start
        timeline_start, timing_key = now, key
        write_json(result_path, result)

    try:
        from poly.fit_poly import fit_integer_polynomial
        from poly.oracle import get_samples
        if config["input_fraction_bits"] > config["input_bits"]:
            raise ValueError("Input fractional bits exceed unsigned input width")
        if config["input_bits"] >= config["io_bits"]:
            raise ValueError("Input format exceeds the fitter's signed I/O bounds")
        timeline("oracle", "oracle_seconds")
        samples = get_samples(
            config["input_bits"], FUNCTIONS[config["function"]][0],
            input_fraction_bits=config["input_fraction_bits"],
            output_fraction_bits=config["output_fraction_bits"],
        )
        outputs = [lower for _, lower, _ in samples]
        io_min, io_max = -(1 << (config["io_bits"] - 1)), (1 << (config["io_bits"] - 1)) - 1
        if min(outputs) < io_min or max(outputs) > io_max:
            raise OverflowError("Oracle output exceeds signed I/O bounds; no clamping")

        timeline("fit", "fit_seconds")
        polynomial = fit_integer_polynomial(
            samples, config["degree"], coefficient_bits=config["coefficient_bits"],
            constraint_batch_size=config["batch_size"],
            refinement_budget=config["refinement_budget"],
            time_limit=GLOBAL_CONFIG["solver_time_limit"],
            io_bits=config["io_bits"], intermediate_bits=config["intermediate_bits"],
            timings=fit_timings,
        )
        
        result["output_bits"] = max((v if v >= 0 else ~v).bit_length() + 1 for v in outputs)
        timeline("poly_verification", "poly_verification_seconds")
        metrics, segments, mismatch = inspect_polynomial(polynomial, samples, config)
        result.update(metrics)
        write_json(result_path.parent / "polynomial.json", {
            "configuration": config, "segments": segments,
            "evaluation": "select segment, subtract start, integer Horner, arithmetic right shift",
        })
        result["artifact"] = str(Path(CASE_DIR_NAME) / config["case_id"] / "polynomial.json")
        result["status"] = "failed" if mismatch else "passed"
    except Exception:
        result.update(status="error")
        traceback.print_exc()
    finally:
        if timing_key:
            result[timing_key] = time.perf_counter() - timeline_start
        result["solver_seconds"] = fit_timings["solver_seconds"]
        result["case_seconds"] = time.perf_counter() - start
        result["cpu_seconds"] = time.process_time() - cpu_start
        write_json(result_path, result)


def write_sweep_plots(run_dir, rows, *, individual_cases=False):
    from matplotlib.figure import Figure
    from matplotlib.ticker import PercentFormatter

    def grouped_means(group_field, value_field):
        groups = {}
        for row in rows:
            group, value = row.get(group_field), row.get(value_field)
            if isinstance(group, (int, float)) and isinstance(value, (int, float)):
                groups.setdefault(group, []).append(value)
        keys = sorted(groups)
        return keys, [mean(groups[key]) for key in keys]

    def format_axis(axis, ticks, xlabel, ylabel):
        axis.set_xticks(ticks)
        axis.set_xlabel(xlabel)
        axis.set_ylabel(ylabel)
        axis.set_axisbelow(True)
        axis.grid(axis="y", alpha=0.25)
        if not ticks:
            axis.text(0.5, 0.5, "No measurements", ha="center", va="center",
                      transform=axis.transAxes)

    def set_cpu_time_scale(axes, plotted_times):
        maximum = max(plotted_times, default=0)
        axes[0].set_ylim(0, maximum * 1.08 if maximum else 1)

    def plot_cases(axis, field, metric):
        rng = Random(0)
        groups = {}
        for row in rows:
            x, y = row.get(field), row.get(metric)
            if isinstance(x, (int, float)) and isinstance(y, (int, float)):
                groups.setdefault(x, []).append(y)
        ticks = sorted(groups)
        for x in ticks:
            values = groups[x]
            positions = [x + rng.uniform(-0.12, 0.12) for _ in values]
            axis.scatter(positions, values, color="tab:blue", alpha=0.6, s=18)
        if ticks:
            medians = [median(groups[x]) for x in ticks]
            if metric == "cpu_seconds":
                axis.plot(ticks, medians, marker="D", color="black", linewidth=1.4,
                          markersize=4, label="Median", zorder=3)
            else:
                axis.scatter(ticks, medians, marker="D", color="black", s=28,
                             label="Median", zorder=3)
            axis.legend(fontsize="small")
        return ticks

    widths = Figure(figsize=(8, 3), constrained_layout=True)
    axes = widths.subplots(1, 2, sharey=True)
    width_times = []
    for axis, field, label in zip(axes, ("input_bits", "output_bits"),
                                  ("Input width (bits)", "Effective output width (bits)")):
        if individual_cases:
            bits = plot_cases(axis, field, "cpu_seconds")
            width_times.extend(row["cpu_seconds"] for row in rows
                               if isinstance(row.get("cpu_seconds"), (int, float)))
        else:
            bits, times = grouped_means(field, "cpu_seconds")
            axis.plot(bits, times, marker="o")
            width_times.extend(times)
        format_axis(axis, bits, label, "CPU time (s)" if individual_cases else "Mean CPU time (s)")
    set_cpu_time_scale(axes, width_times)
    widths.savefig(run_dir / "runtime_widths.png", dpi=140)

    parameters = Figure(figsize=(8, 3), constrained_layout=True)
    parameter_axes = parameters.subplots(1, 2, sharey=True)
    parameter_times = []
    for axis, field, label in zip(parameter_axes, ("batch_size", "degree"),
                                  ("Constraint batch size", "Polynomial degree")):
        if individual_cases:
            values = plot_cases(axis, field, "cpu_seconds")
            parameter_times.extend(row["cpu_seconds"] for row in rows
                                   if isinstance(row.get("cpu_seconds"), (int, float)))
        else:
            values, times = grouped_means(field, "cpu_seconds")
            axis.plot(values, times, marker="o")
            parameter_times.extend(times)
        format_axis(axis, values, label,
                    "CPU time (s)" if individual_cases else "Mean CPU time (s)")
    set_cpu_time_scale(parameter_axes, parameter_times)
    parameters.savefig(run_dir / "runtime_parameters.png", dpi=140)

    summary = Figure(figsize=(8, 3), constrained_layout=True)
    timing, counts = summary.subplots(1, 2)
    bottoms = None
    for field, label, color in zip(TIME_FRACTION_FIELDS,
                                   ("Oracle", "Solver", "Poly verification"),
                                   ("#f28e2b", "#4e79a7", "#59a14f")):
        degrees, fractions = grouped_means("degree", field)
        timing.bar(degrees, fractions, bottom=bottoms, label=label, color=color)
        if bottoms is None:
            bottoms = fractions
        else:
            bottoms = [base + part for base, part in zip(bottoms, fractions)]
    format_axis(timing, degrees, "Polynomial degree", "Mean share of measured time")
    timing.set_ylim(0, 1)
    timing.yaxis.set_major_formatter(PercentFormatter(1))
    if degrees:
        timing.legend(fontsize="small", loc="lower center")

    if individual_cases:
        degrees = plot_cases(counts, "degree", "polynomial_count")
    else:
        degrees, values = grouped_means("degree", "polynomial_count")
        counts.bar(degrees, values)
    format_axis(counts, degrees, "Polynomial degree",
                "Polynomial count" if individual_cases else "Mean polynomial count")
    summary.savefig(run_dir / "degree_summary.png", dpi=140)

    coefficient_summary = Figure(figsize=(8, 3), constrained_layout=True)
    count_axis, runtime_axis = coefficient_summary.subplots(1, 2)
    if individual_cases:
        coefficient_values = plot_cases(
            count_axis, "coefficient_bits", "polynomial_count")
        runtime_values = plot_cases(
            runtime_axis, "coefficient_bits", "cpu_seconds")
        count_label, runtime_label = "Polynomial count", "CPU time (s)"
    else:
        coefficient_values, counts = grouped_means(
            "coefficient_bits", "polynomial_count")
        runtime_values, runtimes = grouped_means(
            "coefficient_bits", "cpu_seconds")
        count_axis.plot(coefficient_values, counts, marker="o")
        runtime_axis.plot(runtime_values, runtimes, marker="o")
        count_label, runtime_label = "Mean polynomial count", "Mean CPU time (s)"
    format_axis(count_axis, coefficient_values,
                "Coefficient precision (bits)", count_label)
    format_axis(runtime_axis, runtime_values,
                "Coefficient precision (bits)", runtime_label)
    coefficient_summary.savefig(
        run_dir / "coefficient_bits_summary.png", dpi=140)


def render_reports(run_dir, report):
    write_json(run_dir / "run_poly.json", report)

    def table_row(row):
        values = {field: row.get(field, "") for field in FIELDS}
        components = (row.get("oracle_seconds"), row.get("solver_seconds"),
                      row.get("fit_seconds"))
        if all(value is not None for value in components):
            oracle, solver, fit_total = map(float, components)
            poly_verification = max(0.0, fit_total - solver)
            total = oracle + solver + poly_verification
            fractions = ((oracle / total, solver / total, poly_verification / total)
                         if total else (0, 0, 0))
            values.update(zip(TIME_FRACTION_FIELDS, fractions))
        return values

    table_rows = [table_row(row) for row in report["results"]]
    temporary = run_dir / "run_poly.csv.tmp"
    with temporary.open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(table_rows)
    temporary.replace(run_dir / "run_poly.csv")
    lines = ['<!doctype html><html><head><meta charset="utf-8"><title>Polynomial nightly</title>',
             '<style>body{font-family:sans-serif}section{margin:1.5rem 0}details.function-table{margin:1.5rem 0}details.function-table>summary{font-size:1.25rem;font-weight:bold;cursor:pointer}.function-plots{margin:1rem 0 2rem}figure{margin:1rem 0}figure img{max-width:100%;height:auto}.runtime-width-plot{width:800px;max-width:100%}table{border-collapse:collapse;display:block;overflow-x:auto}th,td{border:1px solid #aaa;padding:4px;white-space:nowrap}th{position:sticky;top:0;background:white;text-align:left}.sort-button{font:inherit;color:inherit;background:none;border:0;padding:0;cursor:pointer}.sort-button::after{content:" ↕";color:#777}.sort-button[aria-sort="ascending"]::after{content:" ↑";color:#111}.sort-button[aria-sort="descending"]::after{content:" ↓";color:#111}</style>',
             '</head><body><h1>Polynomial nightly</h1>']

    started_at = report.get("started_at", "")
    finished_at = report.get("finished_at", "")
    lines.append('<section><h2>Run information</h2><p>')
    lines.append(f'<strong>Started:</strong> {escape(str(started_at))} &nbsp; ')
    lines.append(f'<strong>Finished:</strong> {escape(str(finished_at))}')
    lines.append('</p>')

    environment = report.get("environment", {})
    sweep = environment.get("sweep", {})
    function_descriptions = environment.get("functions", {})
    sweep_items = []
    if function_descriptions:
        functions = ", ".join(f'{name} ({description})'
                               for name, description in function_descriptions.items())
        sweep_items.append(("functions", functions))
    for setting, values in sweep.items():
        rendered = ", ".join(map(str, values)) if isinstance(values, (list, tuple)) else str(values)
        sweep_items.append((setting, rendered))
    sweep_items.extend(environment.get("global_config", {}).items())
    sweep_summary = "; ".join(
        f'<strong>{escape(str(setting))}:</strong> {escape(str(value))}'
        for setting, value in sweep_items
    )
    lines.append(f'<section><h2>Sweep</h2><p>{sweep_summary}</p></section>')
    
    summary_plot_dir = run_dir / PLOT_DIR_NAME
    summary_plot_dir.mkdir(parents=True, exist_ok=True)
    write_sweep_plots(summary_plot_dir, table_rows)
    lines.extend((
        f'<figure><img class="runtime-width-plot" src="{PLOT_DIR_NAME}/runtime_widths.png" alt="Mean CPU time by input and effective output width"></figure>',
        f'<figure><img class="runtime-width-plot" src="{PLOT_DIR_NAME}/runtime_parameters.png" alt="Mean CPU time by constraint batch size and polynomial degree"></figure>',
        f'<figure><img class="runtime-width-plot" src="{PLOT_DIR_NAME}/degree_summary.png" alt="Mean runtime fractions and mean polynomial count by degree"></figure>',
        f'<figure><img class="runtime-width-plot" src="{PLOT_DIR_NAME}/coefficient_bits_summary.png" alt="Polynomial count and CPU time by coefficient precision"></figure>',
        '</section>',
    ))



    def sortable_header(field, label, *, rowspan=False):
        span = ' rowspan="2"' if rowspan else ""
        index = TABLE_FIELDS.index(field)
        return (f'<th{span}><button class="sort-button" type="button" '
                f'data-sort-index="{index}" aria-sort="none">{escape(label)}</button></th>')

    for index, function in enumerate(sorted({row["function"] for row in table_rows}), 1):
        rows = [row for row in table_rows if row["function"] == function]
        lines.append(f'<details class="function-table"><summary>{escape(function)} ({len(rows)} cases)</summary><table><thead><tr>')
        lines.extend((
            sortable_header("case_id", "case id", rowspan=True),
            f'<th colspan="{len(CONFIG_FIELDS) - 1}">Configuration</th>',
            sortable_header("output_bits", "Output bits", rowspan=True),
            '<th colspan="3">Time fractions</th>',
            sortable_header("cpu_seconds", "CPU time (s)", rowspan=True),
            sortable_header("status", "Status", rowspan=True),
            '<th colspan="2">Fit summary</th>',
            '<th colspan="2">Files</th>',
        ))
        lines.append('</tr><tr>')
        lines.extend(sortable_header(field, field.replace("_", " "))
                     for field in CONFIG_FIELDS if field != "function")
        lines.extend((
            sortable_header("oracle_fraction", "Oracle time"),
            sortable_header("solver_fraction", "Solver time"),
            sortable_header("poly_verification_fraction", "Poly verification time"),
            sortable_header("polynomial_count", "Polynomial count"),
            sortable_header("mean_fit_iterations", "Mean fit iterations"),
            sortable_header("log", "Log"),
            sortable_header("artifact", "Artifact"),
        ))
        lines.append('</tr></thead><tbody>')
        for row in rows:
            cells = []
            timing_values = [row.get(field, "") for field in TIME_FRACTION_FIELDS]
            timing_max = max((value for value in timing_values if value != ""), default=None)
            for field in TABLE_FIELDS:
                value = row.get(field, "")
                if field in TIME_FRACTION_FIELDS and value != "":
                    label = escape(f"{value:.1%}")
                    if value == timing_max:
                        label = f'<strong>{label}</strong>'
                else:
                    label = escape(f"{value:.6g}" if isinstance(value, float) else str(value))
                if field in ("log", "artifact") and value:
                    label = f'<a href="{escape(str(value), quote=True)}">{field}</a>'
                sort_value = escape(str(value) if value != "" else "", quote=True)
                cells.append(f'<td data-sort-value="{sort_value}">' + label + '</td>')
            lines.append('<tr>' + ''.join(cells) + '</tr>')
        lines.append('</tbody></table></details>')
        plot_dir = run_dir / PLOT_DIR_NAME / "functions" / str(index)
        plot_dir.mkdir(parents=True, exist_ok=True)
        write_sweep_plots(plot_dir, rows, individual_cases=True)
        lines.extend((
            f'<section class="function-plots"><h2>{escape(function)} plots</h2>',
            f'<figure><img class="runtime-width-plot" src="{PLOT_DIR_NAME}/functions/{index}/runtime_widths.png" alt="{escape(function)} CPU time by input and output width"></figure>',
            f'<figure><img class="runtime-width-plot" src="{PLOT_DIR_NAME}/functions/{index}/runtime_parameters.png" alt="{escape(function)} CPU time by constraint batch size and polynomial degree"></figure>',
            f'<figure><img class="runtime-width-plot" src="{PLOT_DIR_NAME}/functions/{index}/degree_summary.png" alt="{escape(function)} timing fractions and polynomial counts by degree"></figure>',
            f'<figure><img class="runtime-width-plot" src="{PLOT_DIR_NAME}/functions/{index}/coefficient_bits_summary.png" alt="{escape(function)} polynomial count and CPU time by coefficient precision"></figure>',
            '</section>',
        ))
    lines.append('''<script>
document.addEventListener("click", (event) => {
  const button = event.target.closest("button[data-sort-index]");
  if (!button) return;
  const table = button.closest("table");
  const body = table.querySelector("tbody");
  const column = Number(button.dataset.sortIndex);
  const ascending = button.getAttribute("aria-sort") !== "ascending";
  const direction = ascending ? 1 : -1;
  const rows = Array.from(body.rows);
  rows.sort((left, right) => {
    const a = left.cells[column].dataset.sortValue || "";
    const b = right.cells[column].dataset.sortValue || "";
    if (!a && !b) return 0;
    if (!a) return 1;
    if (!b) return -1;
    const numberA = Number(a);
    const numberB = Number(b);
    const comparison = Number.isFinite(numberA) && Number.isFinite(numberB)
      ? numberA - numberB
      : a.localeCompare(b, undefined, {numeric: true, sensitivity: "base"});
    return direction * comparison;
  });
  rows.forEach((row) => body.appendChild(row));
  table.querySelectorAll("button[data-sort-index]").forEach((other) => {
    other.setAttribute("aria-sort", other === button
      ? (ascending ? "ascending" : "descending") : "none");
  });
});
</script></body></html>''')
    temporary = run_dir / "index.html.tmp"
    temporary.write_text('\n'.join(lines))
    temporary.replace(run_dir / "index.html")


GLOBAL_CONFIG = {
    "solver_time_limit": 5,  # seconds per SCIP optimize call
}
REPORT_DIR = ROOT / "reports"
CASE_DIR_NAME = "poly_nightly_cases"
PLOT_DIR_NAME = "poly_nightly_plots"


def clean_previous_outputs():
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    for filename in ("index.html", "index.html.tmp", "run_poly.csv",
                     "run_poly.csv.tmp", "run_poly.json", "run_poly.json.tmp"):
        (REPORT_DIR / filename).unlink(missing_ok=True)
    for directory in (CASE_DIR_NAME, PLOT_DIR_NAME, "poly_nightly"):
        path = REPORT_DIR / directory
        if path.exists():
            shutil.rmtree(path)


def configurations():
    parameter_fields = tuple(
        field for field in SWEEP if field not in ("function", "input_format")
    )
    axes = [SWEEP[field] for field in parameter_fields]
    for function in SWEEP.get("function", FUNCTIONS):
        for values in itertools.product(*axes):
            for input_bits, input_fraction_bits in SWEEP["input_format"]:
                yield dict(
                    function=function,
                    input_bits=input_bits,
                    input_fraction_bits=input_fraction_bits,
                    **dict(zip(parameter_fields, values)),
                )


def solver_environment():
    import pyscipopt

    model = pyscipopt.Model("version")
    version = ".".join(str(getattr(model, method)()) for method in (
        "getMajorVersion", "getMinorVersion", "getTechVersion",
    ))
    return version, pyscipopt.__version__


def main():
    clean_previous_outputs()
    configs = list(configurations())
    scip_version, pyscipopt_version = solver_environment()
    run_dir = REPORT_DIR.resolve()
    report = dict(started_at=datetime.now(timezone.utc).isoformat(), status='running',
                  case_count=len(configs), results=[], environment=dict(
                      python=sys.version, platform=platform.platform(),
                      functions={name: details[1] for name, details in FUNCTIONS.items()},
                      sweep=SWEEP, global_config=dict(
                          GLOBAL_CONFIG, scip_version=scip_version,
                          pyscipopt_version=pyscipopt_version)))
    interrupted = False
    infrastructure_error = False
    try:
        for index, config in enumerate(configs, 1):
            case_id = f'{index:05d}'
            config['case_id'] = case_id
            case_dir = run_dir / CASE_DIR_NAME / case_id
            case_dir.mkdir(parents=True)
            result_path = case_dir / 'result.json'
            write_json(case_dir / 'config.json', config)
            row = dict(config, status='running', log=f'{CASE_DIR_NAME}/{case_id}/fit.log')
            report['results'].append(row)
            print(f'[{index}/{len(configs)}] ' + ' '.join(f'{k}={config[k]}' for k in CONFIG_FIELDS), flush=True)
            started = time.perf_counter()
            try:
                with (case_dir / 'fit.log').open('w') as log:
                    with contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
                        run_case(config, result_path)
                row.update(json.loads(result_path.read_text()))
            except KeyboardInterrupt:
                interrupted = True
                if result_path.exists():
                    partial = json.loads(result_path.read_text())
                    row.update({key: value for key, value in partial.items()
                                if key not in ('case_id', 'status', 'log')})
                row.update(status='interrupted', error='Interrupted by user')
            row['wall_seconds'] = time.perf_counter() - started
            write_json(result_path, row)
            print(f'  {row["status"]} ({row["wall_seconds"]:.3f}s)', flush=True)
            if interrupted:
                break
    except KeyboardInterrupt:
        interrupted = True
    except Exception:
        infrastructure_error = True
        raise
    finally:
        report['status'] = ('interrupted' if interrupted else
                            'error' if infrastructure_error else 'complete')
        report['finished_at'] = datetime.now(timezone.utc).isoformat()
        render_reports(run_dir, report)
    print(f'Report: {run_dir / "index.html"}', flush=True)
    if interrupted:
        return 130
    return int(any(row['status'] in ('error', 'failed') for row in report['results']))


if __name__ == '__main__':
    raise SystemExit(main())
