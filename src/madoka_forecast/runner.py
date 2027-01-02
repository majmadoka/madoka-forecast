"""Autonomous end-to-end tournament forecasting runner (0%-HITL).

Workflow per open question:
1. Build Semantic Forecast Contract & detect quantitative domains.
2. Pre-fetch primary resolution-source pages + Polymarket cross-market priors.
3. Invoke autonomous frontier reasoner (`agy -p`) with strict JSON schema &
   access to `madoka-forecast weather` / `madoka-forecast deribit` / web search.
4. Aggregate multi-pass predictions (log-odds pool for binary/MC, linear pool
   for CDFs), enforce tail-safe Metaculus invariants, submit + post private
   reasoning comment, and log to `data/live_submissions.jsonl`.
"""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from madoka_forecast.cdf import cdf_from_quantiles, sanitize_cdf, validate_cdf
from madoka_forecast.contract import ForecastContract, build_contract
from madoka_forecast.metaculus import MetaculusClient, MetaculusQuestion, normalize_mc_probs
from madoka_forecast.tools.defillama import (
    extract_defillama_targets,
    fetch_defillama_chain_tvl,
    fetch_defillama_protocol_tvl,
)
from madoka_forecast.tools.deribit import fetch_nearest_implied_distribution
from madoka_forecast.tools.kalshi import search_kalshi_priors
from madoka_forecast.tools.manifold import search_manifold_priors
from madoka_forecast.tools.markets import (
    extract_fred_series,
    extract_market_tickers,
    fetch_fred_series,
    fetch_market_summary,
)
from madoka_forecast.tools.polymarket import extract_search_query, search_polymarket_priors
from madoka_forecast.tools.web import fetch_page_text

PROJECT_ROOT = Path(__file__).resolve().parents[2]
LIVE_LOG_PATH = PROJECT_ROOT / "data" / "live_submissions.jsonl"


@dataclass
class ForecastResult:
    post_id: int
    question_id: int
    question_type: str
    prob_yes: float | None = None
    option_probs: dict[str, float] | None = None
    cdf: list[float] | None = None
    quantiles: dict[str, float] | None = None
    reasoning_markdown: str = ""
    passes: int = 1


def build_research_dossier(q: MetaculusQuestion, contract: ForecastContract) -> str:
    """Collect zero-key primary-source excerpts & cross-market priors before reasoning."""
    parts = [
        contract.to_prompt_block(),
        "",
        "=== FULL DESCRIPTION ===",
        q.description[:3000],
        "",
        "=== RESOLUTION CRITERIA ===",
        q.resolution_criteria[:3000],
    ]
    if q.fine_print.strip():
        parts.extend(["", "=== FINE PRINT ===", q.fine_print[:2000]])

    # Pre-fetch up to 2 primary resolution URLs
    fetched = 0
    for url in contract.resolution_urls:
        if any(skip in url.lower() for skip in (".png", ".jpg", ".pdf", "wikipedia.org")):
            continue
        page = fetch_page_text(url, timeout=10, max_chars=2500)
        if page.ok and page.text:
            parts.extend(
                [
                    "",
                    f"=== PRIMARY SOURCE SNAPSHOT ({url}) ===",
                    f"Title: {page.title}",
                    page.text,
                ]
            )
            fetched += 1
        if fetched >= 2:
            break

    # Cross-market prediction priors (Polymarket + Kalshi + Manifold, fetched concurrently)
    want_pm = "polymarket_prior" in contract.suggested_tools
    want_kalshi = "kalshi_prior" in contract.suggested_tools
    want_manifold = "manifold_prior" in contract.suggested_tools
    search_q = extract_search_query(q.title, max_terms=6)
    if search_q and (want_pm or want_kalshi or want_manifold):
        pm_priors: list[Any] = []
        kalshi_priors: list[Any] = []
        manifold_priors: list[Any] = []
        with ThreadPoolExecutor(max_workers=3) as pool:
            f_pm = (
                pool.submit(search_polymarket_priors, search_q, limit=3, min_relevance=0.25)
                if want_pm
                else None
            )
            f_kal = (
                pool.submit(search_kalshi_priors, search_q, limit=3, min_relevance=0.25)
                if want_kalshi
                else None
            )
            f_man = (
                pool.submit(search_manifold_priors, search_q, limit=3, min_relevance=0.25)
                if want_manifold
                else None
            )
            if f_pm is not None:
                try:
                    pm_priors = f_pm.result()
                except Exception:
                    pm_priors = []
            if f_kal is not None:
                try:
                    kalshi_priors = f_kal.result()
                except Exception:
                    kalshi_priors = []
            if f_man is not None:
                try:
                    manifold_priors = f_man.result()
                except Exception:
                    manifold_priors = []

        if pm_priors:
            parts.extend(["", f"=== POLYMARKET CROSS-MARKET PRIORS (query: {search_q!r}) ==="])
            for p in pm_priors:
                pairs = ", ".join(f"{o}={v:.3f}" for o, v in zip(p.outcomes, p.prices))
                parts.append(f"- [vol=${p.volume_usd:,.0f}, rel={p.relevance:.2f}] {p.question} -> {pairs}")

        if kalshi_priors:
            parts.extend(["", f"=== KALSHI CFTC CROSS-MARKET PRIORS (query: {search_q!r}) ==="])
            for kp in kalshi_priors:
                ladder = ", ".join(f"{c.label}={c.prob_yes:.3f}" for c in kp.contracts)
                parts.append(
                    f"- [{kp.category or 'Market'}, vol={kp.total_volume:,}, rel={kp.relevance:.2f}] "
                    f"{kp.event_title} ({kp.event_ticker}) -> {ladder}"
                )

        if manifold_priors:
            parts.extend(["", f"=== MANIFOLD CROSS-MARKET PRIORS (query: {search_q!r}) ==="])
            for mp in manifold_priors:
                parts.append(
                    f"- [{mp.unique_bettors} bettors, liq={mp.liquidity:,.0f}, rel={mp.relevance:.2f}] "
                    f"{mp.question} -> Yes={mp.prob_yes:.3f} (close {mp.close_date or 'n/a'})"
                )

    # Live Deribit options-implied CDF priors for BTC / ETH
    if "deribit_options_cdf" in contract.suggested_tools:
        core_low = f"{q.title} {q.resolution_criteria}".lower()
        currencies: list[str] = []
        if re.search(r"\b(?:btc|bitcoin)\b", core_low):
            currencies.append("BTC")
        if re.search(r"\b(?:eth|ethereum)\b", core_low):
            currencies.append("ETH")
        target_dt = datetime.now(timezone.utc)
        if q.scheduled_resolve_time:
            try:
                target_dt = datetime.fromisoformat(q.scheduled_resolve_time.replace("Z", "+00:00"))
            except ValueError:
                pass
        deribit_lines: list[str] = []
        for cur in currencies[:2]:
            try:
                dist = fetch_nearest_implied_distribution(cur, target_dt, timeout=15)
                qs = dist.summary_quantiles()
                q_str = ", ".join(f"q{k}=${v:,.0f}" for k, v in qs.items())
                deribit_lines.append(
                    f"- Deribit {dist.currency}-{dist.expiry} (spot/fwd=${dist.underlying_price:,.2f}): "
                    f"risk-neutral quantiles: {q_str}"
                )
            except Exception:
                continue
        if deribit_lines:
            parts.extend(["", "=== LIVE DERIBIT OPTIONS-IMPLIED PRIORS ===", *deribit_lines])

    # Live Yahoo Finance quantitative priors for equities / indices / commodities / FX
    if "market_data_prior" in contract.suggested_tools:
        tickers = extract_market_tickers(
            " ".join([q.title, q.resolution_criteria, q.description]),
            max_tickers=2,
        )
        horizon_d = (
            max(1.0, contract.horizon_days)
            if (contract.horizon_days is not None and contract.horizon_days > 0)
            else 14.0
        )
        market_lines: list[str] = []
        for sym in tickers:
            try:
                ms = fetch_market_summary(sym, timeout=12)
                qs = ms.horizon_quantiles(horizon_d)
                q_str = ", ".join(f"q{k}={v}" for k, v in qs.items())
                v20 = f"{ms.vol_20d_ann:.1%}" if ms.vol_20d_ann is not None else "n/a"
                v60 = f"{ms.vol_60d_ann:.1%}" if ms.vol_60d_ann is not None else "n/a"
                market_lines.append(
                    f"- {ms.symbol} ({ms.name}): spot={ms.latest_price} {ms.currency} "
                    f"(as of {ms.latest_date}), vol20d={v20}, vol60d={v60}; "
                    f"{horizon_d:.1f}d fat-tail log-normal prior: {q_str}"
                )
            except Exception:
                continue
        if market_lines:
            parts.extend(["", "=== LIVE MARKET QUANTITATIVE PRIORS (Yahoo Finance v8) ===", *market_lines])

    # Live FRED official macro series priors (US-scoped + explicit FRED URLs)
    full_text = " ".join([q.title, q.resolution_criteria, q.description])
    if "market_data_prior" in contract.suggested_tools or "fred.stlouisfed.org" in full_text.lower():
        fred_ids = extract_fred_series(full_text, max_series=2)
        fred_lines: list[str] = []
        for sid in fred_ids:
            try:
                fs = fetch_fred_series(sid, timeout=12)
                recent_str = ", ".join(f"{d}:{v:g}" for d, v in fs.recent)
                delta_str = ", ".join(f"{d}:{dv:+g}" for d, dv in fs.recent_deltas[-5:])
                stats_bits = []
                if fs.mean_4 is not None:
                    stats_bits.append(f"4-obs mean={fs.mean_4:g}")
                if fs.delta_mean_6 is not None:
                    sd_part = f" (sd={fs.delta_sd_6:g})" if fs.delta_sd_6 is not None else ""
                    stats_bits.append(f"6-obs delta mean={fs.delta_mean_6:+g}{sd_part}")
                stats_str = "; ".join(stats_bits)
                fred_lines.append(
                    f"- FRED {fs.series_id}: latest={fs.latest_value:g} ({fs.latest_date}), "
                    f"{stats_str} | recent=[{recent_str}] | deltas=[{delta_str}]"
                )
            except Exception:
                continue
        if fred_lines:
            parts.extend(["", "=== LIVE MACRO SERIES PRIORS (FRED Official CSV) ===", *fred_lines])

    # Live DeFiLlama TVL priors for chain / protocol TVL questions
    if "defillama_tvl" in contract.suggested_tools or "defillama.com" in full_text.lower():
        dl_targets = extract_defillama_targets(full_text, max_targets=2)
        horizon_d = (
            max(1.0, contract.horizon_days)
            if (contract.horizon_days is not None and contract.horizon_days > 0)
            else 14.0
        )
        dl_lines: list[str] = []
        for kind, name in dl_targets:
            try:
                ds = (
                    fetch_defillama_chain_tvl(name, timeout=12)
                    if kind == "chain"
                    else fetch_defillama_protocol_tvl(name, timeout=12)
                )
                qs = ds.horizon_quantiles(horizon_d)
                q_str = ", ".join(f"q{k}=${v:,.0f}" for k, v in qs.items())
                c7 = f"{ds.change_7d_pct:+.1f}%" if ds.change_7d_pct is not None else "n/a"
                c30 = f"{ds.change_30d_pct:+.1f}%" if ds.change_30d_pct is not None else "n/a"
                v30 = f"{ds.vol_30d_ann:.1%}" if ds.vol_30d_ann is not None else "n/a"
                dl_lines.append(
                    f"- DeFiLlama {ds.kind} {ds.name}: latest=${ds.latest_tvl_usd:,.0f} "
                    f"(as of {ds.latest_date}), 7d={c7}, 30d={c30}, vol30d={v30}; "
                    f"{horizon_d:.1f}d fat-tail log-normal prior: {q_str}"
                )
            except Exception:
                continue
        if dl_lines:
            parts.extend(["", "=== LIVE DEFI TVL PRIORS (DeFiLlama API) ===", *dl_lines])

    return "\n".join(parts)


def _schema_instruction(q: MetaculusQuestion) -> str:
    if q.question_type == "binary":
        return (
            'Return a single ```json ... ``` block with:\n'
            '{"prob_yes": <float in [0.005, 0.995]>, "reasoning_markdown": "<concise structured markdown>"}'
        )
    if q.question_type == "multiple_choice":
        opts_json = json.dumps(list(q.options))
        return (
            f"Options are EXACTLY: {opts_json}\n"
            'Return a single ```json ... ``` block with:\n'
            '{"option_probs": {<exact option string>: <float>, ...}, "reasoning_markdown": "<concise structured markdown>"}'
        )
    assert q.scaling is not None
    return (
        f"Numeric/discrete range: [{q.scaling.range_min}, {q.scaling.range_max}] "
        f"(open_lower={q.scaling.open_lower_bound}, open_upper={q.scaling.open_upper_bound}, unit={q.unit or 'N/A'}).\n"
        'Return a single ```json ... ``` block with strictly increasing quantile values:\n'
        '{"quantiles": {"0.05": <num>, "0.20": <num>, "0.50": <num>, "0.80": <num>, "0.95": <num>}, '
        '"reasoning_markdown": "<concise structured markdown>"}'
    )


def build_agent_prompt(q: MetaculusQuestion, dossier: str, pass_idx: int) -> str:
    angle = (
        "Focus first on outside-view base rates, quantitative APIs, and historical reference classes before updating on recent evidence."
        if pass_idx % 2 == 0
        else "Focus first on live primary-source evidence, current run-rates, and tail-risk failure modes, then sanity-check against base rates."
    )
    return (
        "You are `madoka`, an autonomous superforecaster competing in Metaculus FutureEval.\n"
        f"Current UTC time: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}.\n"
        f"Pass perspective: {angle}\n\n"
        "Available local quantitative CLI tools you may run via shell if relevant:\n"
        "- Weather ensemble (80 ECMWF+GFS members): `PYTHONPATH=src python3 -m madoka_forecast.cli weather --lat <LAT> --lon <LON> --var <VAR> --time <YYYY-MM-DD or YYYY-MM-DDTHH:00> [--ge X | --lt X]`\n"
        "- Deribit crypto options-implied CDF: `PYTHONPATH=src python3 -m madoka_forecast.cli deribit --currency BTC --nearest-date YYYY-MM-DD` (or `--expiry 29JAN27`)\n"
        "- Cross-market priors (Polymarket / Kalshi CFTC / Manifold): `PYTHONPATH=src python3 -m madoka_forecast.cli kalshi \"<query>\"` | `polymarket \"<query>\"` | `manifold \"<query>\"`\n"
        "- Equities / Indices / Yields / FX / Commodities (Yahoo Finance v8 spot, realized vol & horizon quantiles): `PYTHONPATH=src python3 -m madoka_forecast.cli market --ticker <e.g. NVDA, ^GSPC, ^TNX, GC=F, CL=F, EURUSD=X> [--days 30] [--above X | --below X]`\n"
        "- FRED macro series CSV: `PYTHONPATH=src python3 -m madoka_forecast.cli fred --series <e.g. DFF, CPIAUCSL, UNRATE, DGS10>`\n"
        "- DeFiLlama TVL & volatility prior: `PYTHONPATH=src python3 -m madoka_forecast.cli defillama --chain <e.g. Ethereum, Stable> [--days 14]` (or `--protocol <slug>`)\n"
        "- You also have live web search for fresh facts.\n\n"
        "Calibration discipline:\n"
        "- NEVER output 0% or 100%; guard tails carefully under proper log scoring.\n"
        "- Double-check exact units, timezones, and resolution criteria before finalizing numbers.\n"
        "- Be focused and time-efficient: limit lookups to 2-3 targeted tool/search calls, then output the final JSON block promptly.\n"
        "- Do NOT read or modify any personal files outside this repository.\n\n"
        f"{dossier}\n\n"
        f"{_schema_instruction(q)}\n"
    )


def extract_json_block(text: str) -> dict[str, Any]:
    """Extract the last fenced JSON block (or raw JSON object) from LLM output."""
    fenced = re.findall(r"```json\s*(\{.*?\})\s*```", text, flags=re.S)
    candidates = list(reversed(fenced))
    if not candidates:
        brace = re.findall(r"(\{.*\})", text, flags=re.S)
        candidates = list(reversed(brace))
    for cand in candidates:
        try:
            obj = json.loads(cand)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            continue
    raise ValueError(f"Could not parse JSON forecast block from model output (len={len(text)})")


def resolve_agy_bin() -> str:
    env_bin = os.environ.get("AGY_BIN", "").strip()
    if env_bin:
        return env_bin
    found = shutil.which("agy")
    if found:
        return found
    fallback = Path.home() / ".local" / "bin" / "agy"
    if fallback.is_file():
        return str(fallback)
    return "agy"


def invoke_agy_reasoner(prompt: str, *, model: str | None = None, timeout: int = 360) -> dict[str, Any]:
    """Run one headless reasoning pass via `agy -p` in the repo directory."""
    cmd = [resolve_agy_bin(), "--output-format", "text"]
    eff_model = model or os.environ.get("MADOKA_FORECAST_MODEL", "").strip() or None
    if eff_model:
        cmd.extend(["--model", eff_model])
    cmd.extend(["-p", prompt])
    env = dict(os.environ)
    for k in ("SSH_CONNECTION", "SSH_CLIENT", "SSH_TTY"):
        env.pop(k, None)
    proc = subprocess.run(
        cmd,
        cwd=str(PROJECT_ROOT),
        env=env,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"agy reasoner failed (rc={proc.returncode}): {proc.stderr[:400]}")
    return extract_json_block(proc.stdout)


def aggregate_binary(probs: list[float]) -> float:
    """Aggregate binary probabilities in log-odds space (geometric pool)."""
    logits = []
    for p in probs:
        pc = min(0.995, max(0.005, float(p)))
        logits.append(math.log(pc / (1.0 - pc)))
    mean_l = sum(logits) / len(logits)
    return round(1.0 / (1.0 + math.exp(-mean_l)), 4)


def aggregate_cdfs(cdfs: list[list[float]], q: MetaculusQuestion) -> list[float]:
    assert q.scaling is not None
    m = len(cdfs[0])
    avg = [sum(c[i] for c in cdfs) / len(cdfs) for i in range(m)]
    return sanitize_cdf(avg, q.scaling, uniform_mix=0.01)


def forecast_question(
    q: MetaculusQuestion,
    *,
    passes: int = 1,
    model: str | None = None,
    concurrency: int = 2,
    reasoner_fn=invoke_agy_reasoner,
) -> ForecastResult:
    """Run full contract -> dossier -> N-pass reasoning -> calibrated aggregation."""
    contract = build_contract(q)
    dossier = build_research_dossier(q, contract)

    prompts = [build_agent_prompt(q, dossier, pass_idx=i) for i in range(passes)]
    workers = max(1, min(passes, concurrency))
    raw_outputs: list[dict[str, Any]] = []
    pass_errors: list[str] = []
    if workers > 1:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(reasoner_fn, p, model=model) for p in prompts]
            for idx, fut in enumerate(futures, 1):
                try:
                    raw_outputs.append(fut.result())
                except Exception as exc:
                    pass_errors.append(f"pass {idx}: {type(exc).__name__}: {str(exc)[:200]}")
    else:
        for idx, p in enumerate(prompts, 1):
            try:
                raw_outputs.append(reasoner_fn(p, model=model))
            except Exception as exc:
                pass_errors.append(f"pass {idx}: {type(exc).__name__}: {str(exc)[:200]}")

    if not raw_outputs:
        raise RuntimeError(f"All {passes} reasoning passes failed: {'; '.join(pass_errors)}")

    eff_passes = len(raw_outputs)
    notes = []
    for i, out in enumerate(raw_outputs, 1):
        md = str(out.get("reasoning_markdown") or "").strip()
        if md:
            notes.append(f"#### Pass {i}\n{md}" if eff_passes > 1 else md)
    combined_md = (
        f"### madoka-forecast v0.5 ({eff_passes}-pass ensemble, multi-market priors + t5-PCHIP CDF)\n"
        f"- Domains: `{', '.join(contract.domains)}` | Tools: `{', '.join(contract.suggested_tools)}`\n\n"
        + "\n\n".join(notes)
    )

    if q.question_type == "binary":
        valid_probs: list[float] = []
        for o in raw_outputs:
            try:
                val = float(o["prob_yes"])
                if math.isfinite(val):
                    valid_probs.append(val)
            except (KeyError, TypeError, ValueError):
                continue
        if not valid_probs:
            raise ValueError("No valid prob_yes found across reasoning passes")
        p = aggregate_binary(valid_probs)
        return ForecastResult(
            post_id=q.post_id,
            question_id=q.question_id,
            question_type="binary",
            prob_yes=p,
            reasoning_markdown=combined_md,
            passes=len(valid_probs),
        )

    if q.question_type == "multiple_choice":
        valid_mc = [o for o in raw_outputs if isinstance(o.get("option_probs"), dict) and o["option_probs"]]
        if not valid_mc:
            raise ValueError("No valid option_probs found across reasoning passes")
        # Geometric average in probability space per option, then normalize
        agg: dict[str, float] = {}
        for opt in q.options:
            vals = [max(0.002, float(o["option_probs"].get(opt, 0.002))) for o in valid_mc]
            agg[opt] = math.exp(sum(math.log(v) for v in vals) / len(vals))
        norm = normalize_mc_probs(agg, q.options)
        return ForecastResult(
            post_id=q.post_id,
            question_id=q.question_id,
            question_type="multiple_choice",
            option_probs=norm,
            reasoning_markdown=combined_md,
            passes=len(valid_mc),
        )

    assert q.scaling is not None
    cdfs: list[list[float]] = []
    valid_qmaps: list[dict[float, float]] = []
    for o in raw_outputs:
        try:
            qmap = {float(k): float(v) for k, v in (o.get("quantiles") or {}).items()}
            if len(qmap) < 2:
                continue
            ordered = sorted(qmap.items())
            if not all(0.0 < p < 1.0 and math.isfinite(v) for p, v in ordered):
                continue
            vals = [v for _, v in ordered]
            if any(vals[i] > vals[i + 1] for i in range(len(vals) - 1)) or vals[-1] <= vals[0]:
                continue
            cdfs.append(cdf_from_quantiles(qmap, q.scaling, uniform_mix=0.02))
            valid_qmaps.append(qmap)
        except Exception:
            continue
    if not cdfs:
        raise ValueError("No valid quantile CDF produced across reasoning passes")
    pooled_q: dict[str, float] = {}
    common_keys = sorted(set.intersection(*(set(m.keys()) for m in valid_qmaps)))
    for k in common_keys:
        pooled_q[str(k)] = round(sum(m[k] for m in valid_qmaps) / len(valid_qmaps), 6)
    final_cdf = aggregate_cdfs(cdfs, q) if len(cdfs) > 1 else cdfs[0]
    errs = validate_cdf(final_cdf, q.scaling)
    if errs:
        raise ValueError(f"Final CDF failed validation: {errs}")
    return ForecastResult(
        post_id=q.post_id,
        question_id=q.question_id,
        question_type=q.question_type,
        cdf=final_cdf,
        quantiles=pooled_q,
        reasoning_markdown=combined_md,
        passes=len(cdfs),
    )


def submit_result(
    cli: MetaculusClient,
    q: MetaculusQuestion,
    res: ForecastResult,
    *,
    dry_run: bool = True,
) -> dict[str, Any]:
    if res.question_type == "binary":
        assert res.prob_yes is not None
        pred_resp = cli.submit_binary(q.question_id, res.prob_yes, dry_run=dry_run)
    elif res.question_type == "multiple_choice":
        assert res.option_probs is not None
        pred_resp = cli.submit_multiple_choice(q, res.option_probs, dry_run=dry_run)
    else:
        assert res.cdf is not None
        pred_resp = cli.submit_cdf(q, res.cdf, dry_run=dry_run)

    cmt_resp = cli.post_private_comment(q.post_id, res.reasoning_markdown, dry_run=dry_run)

    if not dry_run:
        LIVE_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        record = {
            "submitted_at": datetime.now(timezone.utc).isoformat(),
            "post_id": q.post_id,
            "question_id": q.question_id,
            "title": q.title,
            "project_slug": q.project_slug,
            "result": {k: v for k, v in asdict(res).items() if k != "cdf"},
            "cdf_len": len(res.cdf) if res.cdf else None,
            "pred_resp": pred_resp,
            "comment_id": cmt_resp.get("id"),
        }
        with LIVE_LOG_PATH.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    return {"prediction": pred_resp, "comment": cmt_resp}


def poll_tournaments(
    cli: MetaculusClient,
    tournaments: list[str],
    *,
    dry_run: bool = True,
    passes: int = 1,
    model: str | None = None,
    max_questions: int = 10,
) -> list[dict[str, Any]]:
    """Find open unforecasted tournament questions and run autonomous predictions."""
    summary: list[dict[str, Any]] = []
    processed = 0
    seen_ids: set[int] = set()

    for slug in tournaments:
        posts = cli.list_posts(tournament=slug, statuses="open", limit=50)
        for p in posts:
            if p.post_id in seen_ids or processed >= max_questions:
                continue
            seen_ids.add(p.post_id)
            full_q = cli.get_post(p.post_id)
            if full_q.has_my_forecast:
                summary.append({"post_id": full_q.post_id, "tournament": slug, "action": "skipped_already_forecasted"})
                continue
            if full_q.question_type not in ("binary", "multiple_choice", "numeric", "discrete"):
                summary.append({"post_id": full_q.post_id, "tournament": slug, "action": f"skipped_type_{full_q.question_type}"})
                continue
            try:
                res = forecast_question(full_q, passes=passes, model=model)
                sub = submit_result(cli, full_q, res, dry_run=dry_run)
                summary.append(
                    {
                        "post_id": full_q.post_id,
                        "tournament": slug,
                        "type": full_q.question_type,
                        "action": "dry_run" if dry_run else "submitted",
                        "passes": res.passes,
                        "prob_yes": res.prob_yes,
                        "option_probs": res.option_probs,
                        "quantiles": res.quantiles,
                        "api": sub,
                    }
                )
                processed += 1
            except Exception as exc:
                summary.append(
                    {
                        "post_id": full_q.post_id,
                        "tournament": slug,
                        "type": full_q.question_type,
                        "action": "error",
                        "error": f"{type(exc).__name__}: {str(exc)[:300]}",
                    }
                )
                continue
    return summary
