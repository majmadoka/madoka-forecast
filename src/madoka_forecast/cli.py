"""Command-line interface for madoka-forecast."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from madoka_forecast.contract import build_contract
from madoka_forecast.journal import audit_journal
from madoka_forecast.metaculus import MetaculusClient
from madoka_forecast.tools.deribit import fetch_implied_distribution
from madoka_forecast.tools.weather import fetch_daily_ensemble, fetch_hourly_ensemble

DEFAULT_JOURNAL = Path(__file__).resolve().parents[2] / "data" / "shadow_forecasts.jsonl"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="madoka-forecast")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_insp = sub.add_parser("inspect", help="Fetch a Metaculus post and print its Semantic Forecast Contract")
    p_insp.add_argument("post_id", type=int)

    p_w = sub.add_parser("weather", help="Query Open-Meteo multi-model ensemble")
    p_w.add_argument("--lat", type=float, required=True)
    p_w.add_argument("--lon", type=float, required=True)
    p_w.add_argument("--var", required=True, help="e.g. snowfall_sum or temperature_850hPa")
    p_w.add_argument("--time", required=True, help="YYYY-MM-DD (daily) or YYYY-MM-DDTHH:00 (hourly)")
    p_w.add_argument("--ge", type=float, default=None, help="Threshold for P(X >= threshold)")
    p_w.add_argument("--lt", type=float, default=None, help="Threshold for P(X < threshold)")

    p_d = sub.add_parser("deribit", help="Extract Deribit options-implied risk-neutral CDF")
    p_d.add_argument("--currency", default="BTC")
    p_d.add_argument("--expiry", required=True, help="e.g. 1JAN27 or 15JAN27")

    p_a = sub.add_parser("audit", help="Audit shadow forecast journal against live Metaculus resolutions")
    p_a.add_argument("--journal", type=Path, default=DEFAULT_JOURNAL)

    args = parser.parse_args(argv)

    if args.cmd == "inspect":
        cli = MetaculusClient()
        q = cli.get_post(args.post_id)
        contract = build_contract(q)
        print(contract.to_prompt_block())
        if q.community_prediction:
            centers = q.community_prediction.get("centers")
            print("Community centers:", centers)
        return 0

    if args.cmd == "weather":
        if "T" in args.time:
            s = fetch_hourly_ensemble(args.lat, args.lon, args.var, args.time)
        else:
            s = fetch_daily_ensemble(args.lat, args.lon, args.var, args.time)
        out = {
            "variable": s.variable,
            "target_time": s.target_time,
            "members": s.count,
            "mean": round(s.mean, 3),
            "p10": round(s.quantile(0.1), 3),
            "p50": round(s.quantile(0.5), 3),
            "p90": round(s.quantile(0.9), 3),
        }
        if args.ge is not None:
            out[f"P(>={args.ge})"] = round(s.prob_at_least(args.ge), 4)
        if args.lt is not None:
            out[f"P(<{args.lt})"] = round(s.prob_below(args.lt), 4)
        print(json.dumps(out, indent=2))
        return 0

    if args.cmd == "deribit":
        d = fetch_implied_distribution(args.currency, args.expiry)
        print(
            json.dumps(
                {
                    "currency": d.currency,
                    "expiry": d.expiry,
                    "underlying_price": round(d.underlying_price, 2),
                    "strike_cdf_points": d.cdf_points,
                },
                indent=2,
            )
        )
        return 0

    if args.cmd == "audit":
        report = audit_journal(args.journal)
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
