"""Command line entry point: `nbaforecast nightly`."""

import argparse
import logging

import pandas as pd

from . import config, data, injuries, pipeline


def main() -> None:
    parser = argparse.ArgumentParser(prog="nbaforecast")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("ingest", help="download box scores and schedules")
    back = sub.add_parser("backtest", help="walk-forward backtest")
    back.add_argument("--seasons", type=int, nargs="+", default=[2026, 2027])
    sub.add_parser("nightly", help="ingest, score, monitor, retrain if due, forecast")
    sub.add_parser("injuries", help="download every past injury report (slow, run once)")
    sub.add_parser("site", help="rebuild the dashboard data")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    if args.command == "ingest":
        data.ingest(config.current_season(pipeline.utc_now()))
    elif args.command == "backtest":
        pipeline.backtest(args.seasons)
    elif args.command == "injuries":
        today = pipeline.utc_now().tz_localize(None).normalize()
        injuries.backfill(data.load()[1], today - pd.Timedelta(days=1))
    elif args.command == "nightly":
        pipeline.nightly()
    else:
        pipeline.build_site()


if __name__ == "__main__":
    main()
