"""Command-line interface for madoka-forecast."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

from madoka_forecast.contract import build_contract
from madoka_forecast.journal import audit_journal
from madoka_forecast.metaculus import MetaculusClient
from madoka_forecast.runner import LIVE_LOG_PATH, forecast_question, poll_tournaments, submit_result
from madoka_forecast.scorecard import audit_live_submissions
from madoka_forecast.tools.defillama import fetch_defillama_chain_tvl, fetch_defillama_protocol_tvl
from madoka_forecast.tools.deribit import fetch_implied_distribution, fetch_nearest_implied_distribution
from madoka_forecast.tools.kalshi import search_kalshi_priors
from madoka_forecast.tools.manifold import search_manifold_priors
from madoka_forecast.tools.markets import fetch_fred_series, fetch_market_summary
from madoka_forecast.tools.polymarket import search_polymarket_priors
from madoka_forecast.tools.weather import fetch_daily_ensemble, fetch_hourly_ensemble

DEFAULT_JOURNAL = Path(__file__).resolve().parents[2] / "data" / "shadow_forecasts.jsonl"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="madoka-forecast")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("me", help="Check authenticated Metaculus bot identity")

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
    d_grp = p_d.add_mutually_exclusive_group(required=True)
    d_grp.add_argument("--expiry", default=None, help="e.g. 1JAN27 or 29JAN27")
    d_grp.add_argument("--nearest-date", default=None, help="Pick nearest liquid expiry to YYYY-MM-DD")

    p_pm = sub.add_parser("polymarket", help="Search active Polymarket cross-market priors")
    p_pm.add_argument("query")
    p_pm.add_argument("--limit", type=int, default=5)

    p_kal = sub.add_parser("kalshi", help="Search active Kalshi CFTC prediction market priors")
    p_kal.add_argument("query")
    p_kal.add_argument("--limit", type=int, default=3)

    p_man = sub.add_parser("manifold", help="Search active Manifold Markets cross-market priors")
    p_man.add_argument("query")
    p_man.add_argument("--limit", type=int, default=5)

    p_mkt = sub.add_parser("market", help="Fetch Yahoo Finance spot, realized vol, and horizon quantiles")
    p_mkt.add_argument("--ticker", required=True, help="e.g. NVDA, SPY, ^GSPC, ^TNX, GC=F, EURUSD=X")
    p_mkt.add_argument("--range", dest="range_", default="6mo", help="Yahoo chart range (default: 6mo)")
    p_mkt.add_argument("--days", type=float, default=30.0, help="Forecast horizon in calendar days")
    p_mkt.add_argument("--above", type=float, default=None, help="Target level for P(S_T >= target)")
    p_mkt.add_argument("--below", type=float, default=None, help="Target level for P(S_T < target)")

    p_fred = sub.add_parser("fred", help="Fetch official FRED macro series via zero-key CSV")
    p_fred.add_argument("--series", required=True, help="e.g. DFF, CPIAUCSL, UNRATE, DGS10")

    p_dl = sub.add_parser("defillama", help="Fetch zero-key DeFiLlama chain or protocol TVL and volatility prior")
    dl_grp = p_dl.add_mutually_exclusive_group(required=True)
    dl_grp.add_argument("--chain", default=None, help="Chain name (e.g. Ethereum, Solana, Stable)")
    dl_grp.add_argument("--protocol", default=None, help="Protocol slug (e.g. aave, lido, morpho-blue)")
    p_dl.add_argument("--days", type=float, default=14.0, help="Forecast horizon in calendar days")

    p_fc = sub.add_parser("forecast", help="Run autonomous forecast pipeline on a single post")
    p_fc.add_argument("post_id", type=int)
    p_fc.add_argument("--passes", type=int, default=1)
    p_fc.add_argument("--model", default=None)
    p_fc.add_argument("--live", action="store_true", help="Actually submit to Metaculus (default: dry-run)")

    p_poll = sub.add_parser("poll", help="Poll open tournament questions and forecast unsubmitted ones")
    p_poll.add_argument("--tournaments", default="minibench,spring-futureeval-2027")
    p_poll.add_argument("--passes", type=int, default=2)
    p_poll.add_argument("--model", default=None)
    p_poll.add_argument("--max", type=int, default=10)
    p_poll.add_argument("--live", action="store_true", help="Actually submit to Metaculus (default: dry-run)")

    p_a = sub.add_parser("audit", help="Audit shadow forecast journal against live Metaculus resolutions")
    p_a.add_argument("--journal", type=Path, default=DEFAULT_JOURNAL)

    p_st = sub.add_parser("status", help="Summarize live tournament submissions from live_submissions.jsonl")
    p_st.add_argument("--log", type=Path, default=LIVE_LOG_PATH)
    p_st.add_argument("--tail", type=int, default=10)

    p_sc = sub.add_parser("scorecard", help="Audit live tournament submissions with gentle pacing and proper scoring")
    p_sc.add_argument("--log", type=Path, default=LIVE_LOG_PATH)
    p_sc.add_argument("--limit", type=int, default=None, help="Optional cap on number of posts to fetch")
    p_sc.add_argument("--delay", type=float, default=0.35, help="Seconds between Metaculus GET calls (default: 0.35)")
    p_sc.add_argument("--posts", default=None, help="Comma-separated post IDs to check")

    args = parser.parse_args(argv)

    if args.cmd == "me":
        cli = MetaculusClient()
        me = cli.me()
        print(json.dumps({k: me.get(k) for k in ("id", "username", "is_bot", "is_active")}, indent=2))
        return 0

    if args.cmd == "inspect":
        cli = MetaculusClient()
        q = cli.get_post(args.post_id)
        contract = build_contract(q)
        print(contract.to_prompt_block())
        print(f"Status: {q.status} | Already forecasted: {q.has_my_forecast} | Forecasters: {q.nr_forecasters}")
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
        if args.nearest_date:
            dt = datetime.fromisoformat(args.nearest_date).replace(tzinfo=timezone.utc)
            d = fetch_nearest_implied_distribution(args.currency, dt)
        else:
            d = fetch_implied_distribution(args.currency, args.expiry)
        print(
            json.dumps(
                {
                    "currency": d.currency,
                    "expiry": d.expiry,
                    "underlying_price": round(d.underlying_price, 2),
                    "quantiles": d.summary_quantiles(),
                    "strike_cdf_points": d.cdf_points,
                },
                indent=2,
            )
        )
        return 0

    if args.cmd == "polymarket":
        priors = search_polymarket_priors(args.query, limit=args.limit)
        print(
            json.dumps(
                [
                    {
                        "question": p.question,
                        "outcomes": dict(zip(p.outcomes, p.prices)),
                        "volume_usd": p.volume_usd,
                        "relevance": p.relevance,
                        "end_date": p.end_date,
                    }
                    for p in priors
                ],
                indent=2,
                ensure_ascii=False,
            )
        )
        return 0

    if args.cmd == "kalshi":
        priors = search_kalshi_priors(args.query, limit=args.limit)
        print(
            json.dumps(
                [
                    {
                        "event_ticker": p.event_ticker,
                        "event_title": p.event_title,
                        "category": p.category,
                        "total_volume": p.total_volume,
                        "relevance": p.relevance,
                        "contracts": [
                            {
                                "ticker": c.ticker,
                                "label": c.label,
                                "prob_yes": c.prob_yes,
                                "bid": c.yes_bid,
                                "ask": c.yes_ask,
                                "volume": c.volume,
                            }
                            for c in p.contracts
                        ],
                    }
                    for p in priors
                ],
                indent=2,
                ensure_ascii=False,
            )
        )
        return 0

    if args.cmd == "manifold":
        priors = search_manifold_priors(args.query, limit=args.limit)
        print(
            json.dumps(
                [
                    {
                        "question": p.question,
                        "prob_yes": p.prob_yes,
                        "unique_bettors": p.unique_bettors,
                        "liquidity": p.liquidity,
                        "relevance": p.relevance,
                        "close_date": p.close_date,
                        "url": p.url,
                    }
                    for p in priors
                ],
                indent=2,
                ensure_ascii=False,
            )
        )
        return 0

    if args.cmd == "market":
        m = fetch_market_summary(args.ticker, range_=args.range_)
        out: dict[str, object] = {
            "symbol": m.symbol,
            "name": m.name,
            "currency": m.currency,
            "latest_date": m.latest_date,
            "latest_price": m.latest_price,
            "high_52w": m.high_52w,
            "low_52w": m.low_52w,
            "ret_5d": m.ret_5d,
            "ret_20d": m.ret_20d,
            "ret_60d": m.ret_60d,
            "vol_20d_ann": m.vol_20d_ann,
            "vol_60d_ann": m.vol_60d_ann,
            "blended_vol_ann": round(m.blended_vol_ann, 4),
            "horizon_days": args.days,
            "horizon_quantiles": m.horizon_quantiles(args.days),
        }
        if args.above is not None:
            out[f"P(>={args.above})"] = m.prob_above(args.above, args.days)
        if args.below is not None:
            out[f"P(<{args.below})"] = m.prob_below(args.below, args.days)
        print(json.dumps(out, indent=2, ensure_ascii=False))
        return 0

    if args.cmd == "fred":
        f = fetch_fred_series(args.series)
        print(
            json.dumps(
                {
                    "series_id": f.series_id,
                    "latest_date": f.latest_date,
                    "latest_value": f.latest_value,
                    "prev_date": f.prev_date,
                    "prev_value": f.prev_value,
                    "delta": f.delta,
                    "pct_change": f.pct_change,
                    "mean_4": f.mean_4,
                    "delta_mean_6": f.delta_mean_6,
                    "delta_sd_6": f.delta_sd_6,
                    "recent": list(f.recent),
                    "recent_deltas": list(f.recent_deltas),
                    "observations": f.observations,
                },
                indent=2,
                ensure_ascii=False,
            )
        )
        return 0

    if args.cmd == "defillama":
        d = (
            fetch_defillama_chain_tvl(args.chain)
            if args.chain
            else fetch_defillama_protocol_tvl(args.protocol)
        )
        print(
            json.dumps(
                {
                    "kind": d.kind,
                    "name": d.name,
                    "latest_date": d.latest_date,
                    "latest_tvl_usd": d.latest_tvl_usd,
                    "change_7d_pct": d.change_7d_pct,
                    "change_30d_pct": d.change_30d_pct,
                    "vol_30d_ann": d.vol_30d_ann,
                    "observations": d.observations,
                    "horizon_days": args.days,
                    "horizon_quantiles": d.horizon_quantiles(args.days),
                },
                indent=2,
                ensure_ascii=False,
            )
        )
        return 0

    if args.cmd == "forecast":
        cli = MetaculusClient()
        q = cli.get_post(args.post_id)
        res = forecast_question(q, passes=args.passes, model=args.model)
        sub_out = submit_result(cli, q, res, dry_run=not args.live)
        print(
            json.dumps(
                {
                    "post_id": q.post_id,
                    "type": res.question_type,
                    "prob_yes": res.prob_yes,
                    "option_probs": res.option_probs,
                    "quantiles": res.quantiles,
                    "cdf_len": len(res.cdf) if res.cdf else None,
                    "submission": sub_out,
                },
                indent=2,
                ensure_ascii=False,
            )
        )
        return 0

    if args.cmd == "poll":
        cli = MetaculusClient()
        slugs = [s.strip() for s in args.tournaments.split(",") if s.strip()]
        out = poll_tournaments(
            cli,
            slugs,
            dry_run=not args.live,
            passes=args.passes,
            model=args.model,
            max_questions=args.max,
        )
        print(json.dumps(out, indent=2, ensure_ascii=False))
        return 0

    if args.cmd == "audit":
        report = audit_journal(args.journal)
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return 0

    if args.cmd == "status":
        rows = []
        if args.log.exists():
            for line in args.log.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    rows.append(json.loads(line))
        by_project: dict[str, int] = {}
        by_type: dict[str, int] = {}
        for row in rows:
            slug = str(row.get("project_slug") or "unknown")
            qtype = str((row.get("result") or {}).get("question_type") or "unknown")
            by_project[slug] = by_project.get(slug, 0) + 1
            by_type[qtype] = by_type.get(qtype, 0) + 1
        recent = [
            {
                "submitted_at": r.get("submitted_at"),
                "post_id": r.get("post_id"),
                "project": r.get("project_slug"),
                "type": (r.get("result") or {}).get("question_type"),
                "passes": (r.get("result") or {}).get("passes"),
                "title": r.get("title"),
            }
            for r in rows[-max(1, args.tail) :]
        ]
        print(
            json.dumps(
                {
                    "total_live_submissions": len(rows),
                    "by_project": by_project,
                    "by_type": by_type,
                    "recent": recent,
                },
                indent=2,
                ensure_ascii=False,
            )
        )
        return 0

    if args.cmd == "scorecard":
        pids = [int(x.strip()) for x in args.posts.split(",") if x.strip()] if args.posts else None
        report = audit_live_submissions(
            args.log,
            post_ids=pids,
            limit=args.limit,
            delay_s=args.delay,
        )
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
