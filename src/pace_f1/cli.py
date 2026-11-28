"""pace-f1 command-line interface.

Every command consumes a YAML config (README §6). Currently implemented:

    pace-f1 data list-events --years 2018:2026
    pace-f1 data download --config configs/data/pilot.yaml [--no-resume]
    pace-f1 data normalize | clean | build-snapshots | validate
    pace-f1 sim calibrate --years 2024 --scenarios 500
    pace-f1 sim backtest --years 2025,2026
    pace-f1 sim parity
    pace-f1 plan enumerate --year 2025 --round 4 --driver PIA
    pace-f1 plan mcts --year 2025 --round 4 --driver PIA
    pace-f1 plan baselines --year 2025 --round 4
    pace-f1 rl train --config configs/rl/ppo.yaml [--seed 3]
"""

from __future__ import annotations

import json
from pathlib import Path

import typer
import yaml

app = typer.Typer(no_args_is_help=True, add_completion=False)
data_app = typer.Typer(no_args_is_help=True)
app.add_typer(data_app, name="data", help="Data ingestion and ETL commands.")
sim_app = typer.Typer(no_args_is_help=True)
app.add_typer(sim_app, name="sim", help="Simulator calibration and backtest.")
plan_app = typer.Typer(no_args_is_help=True)
app.add_typer(plan_app, name="plan", help="Baseline strategy planners.")
rl_app = typer.Typer(no_args_is_help=True)
app.add_typer(rl_app, name="rl", help="Policy training and evaluation.")


def _parse_years(years: str) -> list[int]:
    if ":" in years:
        lo, hi = years.split(":")
        return list(range(int(lo), int(hi) + 1))
    return [int(y) for y in years.split(",")]


@data_app.command("list-events")
def list_events(
    years: str = typer.Option(..., help="Year range 'A:B' or comma list."),
    sessions: str = typer.Option("", help="Comma list of session ids to filter."),
):
    """Inspect schedules and session availability (reads the official schedule)."""
    from pace_f1.data.fastf1_client import enable_cache
    from pace_f1.data.schedule import iter_sessions

    enable_cache()
    session_filter = [s.strip() for s in sessions.split(",") if s.strip()] or None
    refs = iter_sessions(_parse_years(years), sessions=session_filter, past_only=False)
    current_event = None
    for ref in refs:
        event = (ref.year, ref.round)
        if event != current_event:
            current_event = event
            typer.echo(f"\n{ref.year} R{ref.round:02d} {ref.event_name} [{ref.event_format}]")
        date = ref.date_utc.strftime("%Y-%m-%d %H:%M") if ref.date_utc else "?"
        typer.echo(f"  {ref.session_id:>3}  {ref.session_name:<20} {date} UTC")


@data_app.command("download")
def download(
    config: Path = typer.Option(..., exists=True, help="YAML data config."),
    resume: bool = typer.Option(True, help="Skip sessions already downloaded."),
):
    """Download sessions into the immutable FastF1 raw cache (resumable)."""
    from pace_f1.data.fastf1_client import download_events

    cfg = yaml.safe_load(config.read_text())["data"]
    summary = download_events(
        years=cfg["years"],
        sessions=cfg["sessions"],
        events=cfg.get("events"),
        telemetry=cfg.get("telemetry", False),
        resume=resume,
        pause_s=cfg.get("pause_s", 1.0),
    )
    typer.echo(f"\nDownload summary: {summary}")


@data_app.command("normalize")
def normalize(
    workers: int = typer.Option(24, help="Parallel extraction workers."),
):
    """Build silver lap/result/session parquet tables from the raw cache (offline)."""
    from pace_f1.data.normalize import build_silver_tables

    summary = build_silver_tables(workers=workers)
    typer.echo(f"Silver build summary: {summary}")


@data_app.command("clean")
def clean():
    """Apply §3.6 quality flags; build laps_clean, stints, pit_events tables."""
    from pace_f1.data.cleaning import run_cleaning

    summary = run_cleaning()
    typer.echo(f"Cleaning summary: {summary}")


@data_app.command("build-snapshots")
def build_snapshots_cmd(
    years: str = typer.Option("", help="Optional year filter, e.g. '2024' or '2024,2025'."),
):
    """Build strict decision-time snapshots into the gold zone."""
    from pace_f1.data.snapshots import build_snapshots

    year_list = [int(y) for y in years.split(",") if y.strip()] or None
    summary = build_snapshots(years=year_list)
    typer.echo(f"Snapshot summary: {summary}")


@data_app.command("validate")
def validate():
    """Validate silver tables against the canonical Pandera schemas."""
    import pandas as pd

    from pace_f1.data import schemas
    from pace_f1.settings import SILVER_DIR

    checks = {
        "laps_clean.parquet": schemas.lap_schema,
        "results.parquet": schemas.result_schema,
        "sessions.parquet": schemas.session_schema,
        "weather.parquet": schemas.weather_schema,
        "stints.parquet": schemas.stint_schema,
        "pit_events.parquet": schemas.pit_event_schema,
    }
    failed = False
    for fname, schema in checks.items():
        df = pd.read_parquet(SILVER_DIR / fname)
        try:
            schema.validate(df, lazy=True)
            typer.echo(f"  ok    {fname} ({len(df)} rows)")
        except Exception as exc:  # pandera SchemaErrors
            failed = True
            typer.echo(f"  FAIL  {fname}: {exc}")
    raise typer.Exit(1 if failed else 0)


@sim_app.command("calibrate")
def sim_calibrate(
    years: str = typer.Option("2024", help="Year list, e.g. '2024' or '2025,2026'."),
    scenarios: int = typer.Option(500, help="Stochastic worlds per race."),
    tag: str = typer.Option("", help="Artifact subdirectory name."),
    bins: int = typer.Option(10, help="Reliability bins."),
):
    """Score simulator win/podium/points/head-to-head calibration (README §10.5)."""
    import subprocess
    import sys

    cmd = [
        sys.executable, "scripts/calibrate_simulator.py",
        "--years", years, "--scenarios", str(scenarios), "--bins", str(bins),
    ]
    if tag:
        cmd += ["--tag", tag]
    raise typer.Exit(subprocess.call(cmd))


@sim_app.command("backtest")
def sim_backtest(
    years: str = typer.Option("2025,2026", help="Held-out test seasons."),
    scenarios: int = typer.Option(500, help="Stochastic worlds per race."),
):
    """Run the held-out backtest on the test split (README §19 Gate C)."""
    sim_calibrate(years=years, scenarios=scenarios, tag="backtest", bins=10)


@sim_app.command("parity")
def sim_parity():
    """Run the scalar/vector parity suite (README §10.4)."""
    import subprocess
    import sys

    raise typer.Exit(
        subprocess.call([sys.executable, "-m", "pytest", "tests/simulator_parity", "-q"])
    )


def _plan_setup(year: int, rnd: int, driver: str, scenarios: int, seed: int):
    from pace_f1.sim.inputs import actual_strategies, build_race_inputs
    from pace_f1.sim.rng import make_scenarios

    race = build_race_inputs(year, rnd)
    ids = [c.driver_id for c in race.cars]
    if driver not in ids:
        typer.echo(f"driver {driver!r} not in {year} R{rnd}. Available: {', '.join(sorted(ids))}")
        raise typer.Exit(2)
    base = actual_strategies(year, rnd)
    for d in ids:
        base.setdefault(d, next(iter(base.values())))
    car = next(c for c in race.cars if c.driver_id == driver)
    pool = make_scenarios(scenarios, len(race.cars), race.total_laps, seed=seed)
    return race, base, car, pool


@plan_app.command("enumerate")
def plan_enumerate(
    year: int = typer.Option(..., help="Season."),
    rnd: int = typer.Option(..., "--round", help="Round number."),
    driver: str = typer.Option(..., help="Focal driver id, e.g. PIA."),
    scenarios: int = typer.Option(300, help="CRN scenarios for the refine pass."),
    screen: int = typer.Option(60, help="CRN scenarios for the screening pass."),
    top: int = typer.Option(10, help="How many plans to print."),
    seed: int = typer.Option(7),
):
    """Exhaustively enumerate legal plans and print the strategy frontier."""
    from pace_f1.planners.enumerate import enumerate_plans
    from pace_f1.planners.rollouts import pareto_frontier, screen_and_refine
    from pace_f1.sim.rng import make_scenarios

    race, base, car, pool = _plan_setup(year, rnd, driver, scenarios, seed)
    screen_pool = make_scenarios(screen, len(race.cars), race.total_laps, seed=seed + 1)
    plans, rep = enumerate_plans(race, car)
    typer.echo(rep.describe())
    evals, sr = screen_and_refine(race, base, driver, plans, screen_pool, pool, keep=80)
    typer.echo(f"\nbest {top} of {sr['refined']} refined plans (mean finish position):")
    for e in evals[:top]:
        typer.echo(
            f"  {e._label():<28} meanP={e.mean_position:6.3f}  worst-decile P{e.downside_position:5.2f}"
            f"  win={e.win_prob:.3f} points={e.points_prob:.3f}"
        )
    front = pareto_frontier(evals)
    typer.echo(f"\n{len(front)} non-dominated plans (mean position vs tail risk):")
    for e in front:
        typer.echo(
            f"  {e._label():<28} meanP={e.mean_position:6.3f}  worst-decile P{e.downside_position:5.2f}"
        )


@plan_app.command("mcts")
def plan_mcts(
    year: int = typer.Option(..., help="Season."),
    rnd: int = typer.Option(..., "--round", help="Round number."),
    driver: str = typer.Option(..., help="Focal driver id."),
    scenarios: int = typer.Option(300, help="CRN pool size."),
    iterations: int = typer.Option(400, help="Search iterations."),
    seed: int = typer.Option(7),
):
    """Search pit strategies with MCTS; prints a distribution, not one pit lap."""
    from pace_f1.planners.mcts import StrategyMCTS

    race, base, car, pool = _plan_setup(year, rnd, driver, scenarios, seed)
    mc = StrategyMCTS(race, base, driver, pool, lap_step=3, seed=seed)
    res = mc.run(iterations=iterations, refine=12)
    typer.echo(
        f"best plan {list(res.best_plan.stops)}  mean finish P{res.best_mean_position:.3f}"
        f"  ({res.nodes} nodes, {res.unique_plans_evaluated} plans scored)"
    )
    typer.echo("\nopening-action distribution:")
    for d in res.root_action_distribution[:10]:
        typer.echo(
            f"  {d['action']:<14} visits={d['visits']:4d}  share={d['share']:.3f}"
            f"  meanP={d['mean_position']:.2f}"
        )
    typer.echo("\ncontingent path (most-visited at each depth):")
    for d in res.principal_variation:
        typer.echo(f"  {d['action']:<14} visits={d['visits']:4d}  meanP={d['mean_position']:.2f}")


@plan_app.command("baselines")
def plan_baselines(
    year: int = typer.Option(..., help="Season."),
    rnd: int = typer.Option(..., "--round", help="Round number."),
    drivers: int = typer.Option(3, help="How many focal drivers across the grid."),
):
    """Run every §11 planner on one race and cross-check them (Gate D)."""
    import subprocess
    import sys

    raise typer.Exit(
        subprocess.call([
            sys.executable, "scripts/plan_baselines.py",
            "--year", str(year), "--round", str(rnd), "--drivers", str(drivers),
        ])
    )


@rl_app.command("train")
def rl_train(
    config: Path = typer.Option(..., exists=True, help="YAML with an `rl:` block."),
    seed: int = typer.Option(None, help="Override the config seed."),
    timesteps: int = typer.Option(None, help="Override total_timesteps (smoke tests)."),
):
    """Train the masked feed-forward PPO baseline and evaluate it on held-out races."""
    from pace_f1.rl.ppo import load_config, train

    cfg = load_config(config)
    if seed is not None:
        cfg["seed"] = seed
    if timesteps is not None:
        cfg["total_timesteps"] = timesteps
    summary = train(cfg)
    typer.echo(json.dumps(summary, indent=2, default=str))


@rl_app.command("plot")
def rl_plot(pattern: str = typer.Option("*_rl_*", help="Run-directory glob under artifacts/policies.")):
    """Build the training-curves page (reward + optimiser metrics, all seeds, live or finished)."""
    from pace_f1.rl.plots import build

    out = build(pattern)
    typer.echo(f"wrote {out}")


if __name__ == "__main__":
    app()
