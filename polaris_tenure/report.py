# Copyright (c) 2026, UChicago Argonne, LLC
# BSD OPEN SOURCE LICENSE. Full license can be found in LICENSE.md
from __future__ import annotations

import base64
import io
import re
import sqlite3
import time
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from .changes import check_home_location_change, check_work_location_change
from .estimates import estimate_time_in_home, estimate_time_in_job


def _read_population(iteration_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    database = next(iter(iteration_dir.glob("*-Demand.sqlite")), None)
    if database is None:
        raise FileNotFoundError(f"No *-Demand.sqlite database found in {iteration_dir}")
    with sqlite3.connect(database) as connection:
        households = pd.read_sql_query("SELECT * FROM Household", connection)
        persons = pd.read_sql_query("SELECT * FROM Person", connection)
    households = households.rename(columns={"household": "household_id", "income": "Income", "housing_unit_type": "Housing_unit_type", "time_in_home": "time_in_home"})
    persons = persons.rename(columns={"household": "household_id", "age": "Age", "income": "Income", "gender": "Gender", "journey_to_work_mode": "Journey_To_Work_Mode", "telecommute_level": "Telecommute_Frequency", "time_in_job": "time_in_job"})
    households["Own_Home"] = True
    households["Number_of_Children"] = 0
    households["Number_of_Females"] = 0
    households["Number_of_Students"] = 0
    persons["Is_Fulltime_Worker"] = persons["employment"].fillna(0).gt(0)
    persons["Employment_Industry_Base"] = 0
    persons["flexible_work"] = False
    persons["is_primary_driver"] = ~persons.duplicated("household_id")
    return households, persons


def _runtime_stats(iteration_dir: Path) -> dict[str, object]:
    log = iteration_dir / "log" / "polaris_progress.log"
    if not log.exists():
        return {"log_file": None, "elapsed_seconds": None, "log_lines": 0}
    lines = log.read_text(errors="replace").splitlines()
    timestamps = []
    pattern = re.compile(r"^(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d,\d+)")
    for line in lines:
        match = pattern.match(line)
        if match:
            timestamps.append(pd.to_datetime(match.group(1), format="%Y-%m-%d %H:%M:%S,%f"))
    elapsed = (timestamps[-1] - timestamps[0]).total_seconds() if len(timestamps) > 1 else None
    return {"log_file": str(log), "elapsed_seconds": elapsed, "log_lines": len(lines)}


def _plot(values: dict[int, float], title: str) -> str:
    figure, axis = plt.subplots(figsize=(7, 4))
    axis.plot(list(values), list(values.values()), marker="o")
    axis.set(title=title, xlabel="Years", ylabel="Percent changing")
    axis.set_xticks(list(values))
    axis.set_xlim(1, 20)
    axis.set_ylim(0, 100)
    axis.grid(True, alpha=0.3)
    output = io.BytesIO()
    figure.tight_layout()
    figure.savefig(output, format="png", dpi=140)
    plt.close(figure)
    return base64.b64encode(output.getvalue()).decode("ascii")


def _histogram(values: pd.Series, title: str) -> str:
    figure, axis = plt.subplots(figsize=(7, 4))
    lower = int(values.min())
    upper = int(values.max()) + 1
    axis.hist(values, bins=range(lower, upper + 1), edgecolor="black", align="left")
    axis.set(title=title, xlabel="Years", ylabel="Population")
    axis.set_xlim(lower, upper)
    axis.grid(True, axis="y", alpha=0.3)
    output = io.BytesIO()
    figure.tight_layout()
    figure.savefig(output, format="png", dpi=140)
    plt.close(figure)
    return base64.b64encode(output.getvalue()).decode("ascii")


def generate_application_report(iteration_directory: str | Path, output: str | Path | None = None) -> Path:
    """Generate an HTML tenure application report for one POLARIS iteration directory."""
    calculation_start = time.perf_counter()
    iteration_dir = Path(iteration_directory)
    timings = {}
    start = time.perf_counter()
    households, persons = _read_population(iteration_dir)
    timings["Load SQLite population"] = time.perf_counter() - start
    start = time.perf_counter()
    households["time_in_home"] = estimate_time_in_home(households, persons)
    timings["Estimate time in home"] = time.perf_counter() - start
    start = time.perf_counter()
    persons["time_in_job"] = estimate_time_in_job(households, persons)
    timings["Estimate time in job"] = time.perf_counter() - start
    home = households["time_in_home"].dropna()
    job = persons.loc[persons["Is_Fulltime_Worker"], "time_in_job"].dropna()
    start = time.perf_counter()
    job_changes = {}
    home_changes = {}
    workers = persons.loc[persons["Is_Fulltime_Worker"]].copy()
    for years in range(1, 21):
        workers["timeframe"] = years
        home_input = households.copy()
        home_input["timeframe"] = years
        workers["time_in_job"] = persons.loc[workers.index, "time_in_job"]
        job_changes[years] = 100 * check_work_location_change(pd.DataFrame(), workers).mean()
        home_changes[years] = 100 * check_home_location_change(home_input, persons).mean()
    timings["Calculate 20-year job/housing changes"] = time.perf_counter() - start
    start = time.perf_counter()
    images = (_histogram(home, "Time in home distribution"), _histogram(job, "Time in job distribution"), _plot(job_changes, "Workers changing jobs"), _plot(home_changes, "Households changing homes"))
    timings["Render plots"] = time.perf_counter() - start
    calculation_seconds = time.perf_counter() - calculation_start
    report_path = Path(output) if output else iteration_dir / "polaris_tenure_report.html"
    runtime_text = f"{calculation_seconds:.1f} seconds"
    timing_rows = "".join(f"<tr><td>{name}</td><td>{duration:.3f}</td></tr>" for name, duration in timings.items())
    html = f"""<!doctype html><html><head><meta charset='utf-8'><title>POLARIS tenure report</title><style>body{{font-family:sans-serif;max-width:1100px;margin:auto}}table{{border-collapse:collapse;margin:1em 0}}th,td{{border:1px solid #ccc;padding:.4em .8em;text-align:right}}th:first-child,td:first-child{{text-align:left}}img{{max-width:48%;margin:1%}}</style></head><body>
<h1>POLARIS tenure application report</h1><p><b>Iteration:</b> {iteration_dir}</p>
<h2>Application summary</h2><table><tr><th>Metric</th><th>Value</th></tr><tr><td>Households</td><td>{len(households):,}</td></tr><tr><td>Persons</td><td>{len(persons):,}</td></tr><tr><td>Workers</td><td>{len(workers):,}</td></tr><tr><td>Total report runtime (seconds)</td><td>{calculation_seconds:.3f}</td></tr></table>
<h2>Runtime by calculation</h2><table><tr><th>Calculation</th><th>Seconds</th></tr>{timing_rows}</table>
<h2>Tenure distributions</h2><img src='data:image/png;base64,{images[0]}'><img src='data:image/png;base64,{images[1]}'>
<h2>Job changes</h2><img src='data:image/png;base64,{images[2]}'>
<h2>Housing changes</h2><img src='data:image/png;base64,{images[3]}'>
</body></html>"""
    report_path.write_text(html)
    return report_path
