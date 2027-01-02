"""Semantic Contract Extractor & Quantitative Tool Router.

Locks down resolution criteria, exact units, time horizon, open/closed bounds,
and routes questions to zero-key quantitative data fetchers before any reasoning.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime, timezone

from madoka_forecast.metaculus import MetaculusQuestion


@dataclass(frozen=True)
class ForecastContract:
    post_id: int
    question_id: int
    title: str
    question_type: str
    domains: tuple[str, ...]
    suggested_tools: tuple[str, ...]
    unit: str
    bounds_summary: str
    horizon_days: float | None
    resolution_urls: tuple[str, ...]
    warnings: tuple[str, ...]

    def to_prompt_block(self) -> str:
        lines = [
            f"=== SEMANTIC FORECAST CONTRACT (#{self.post_id} / Q#{self.question_id}) ===",
            f"Title: {self.title}",
            f"Type: {self.question_type} | Unit: {self.unit or 'N/A'}",
            f"Bounds: {self.bounds_summary}",
            f"Horizon: {f'{self.horizon_days:.1f} days' if self.horizon_days is not None else 'unknown'}",
            f"Domains: {', '.join(self.domains)} | Tools: {', '.join(self.suggested_tools)}",
        ]
        if self.resolution_urls:
            lines.append("Primary Resolution Sources: " + ", ".join(self.resolution_urls[:5]))
        if self.warnings:
            lines.append("Guardrail Warnings: " + " ; ".join(self.warnings))
        return "\n".join(lines)


def _parse_iso(ts: str | None) -> datetime | None:
    if not ts:
        return None
    try:
        return datetime.fromisoformat(ts.replace("Z", "+00:00"))
    except ValueError:
        return None


def _has_any(blob: str, patterns: tuple[str, ...]) -> bool:
    return any(re.search(pat, blob) is not None for pat in patterns)


def build_contract(q: MetaculusQuestion, *, now: datetime | None = None) -> ForecastContract:
    now_dt = now or datetime.now(timezone.utc)
    core_raw = " ".join([q.title, q.resolution_criteria])
    core_blob = core_raw.lower()
    raw_blob = " ".join([q.title, q.description, q.resolution_criteria, q.fine_print])
    blob = raw_blob.lower()

    domains: list[str] = []
    tools: list[str] = []

    is_winter_sport = _has_any(
        core_blob,
        (
            r"\bworld cup\b",
            r"\bdownhill\b",
            r"\bslalom\b",
            r"\bfis\b",
            r"\bski(?:ing)?\b",
            r"\bsnowboard(?:ing)?\b",
            r"\bbiathlon\b",
        ),
    )

    if _has_any(
        core_blob,
        (
            r"\bsnowfall\b",
            r"\btemperature\b",
            r"\b850\s*hpa\b",
            r"\bhpa\b",
            r"\btropical cyclone\b",
            r"\bhurricane\b",
            r"\bprecipitation\b",
            r"\brainfall\b",
            r"\bwind speed\b",
            r"\bcelsius\b",
            r"\bfahrenheit\b",
            r"\bnws\b",
            r"\bnoaa\b",
            r"\bmet office\b",
            r"\bavalanche\b",
        ),
    ) or (not is_winter_sport and _has_any(core_blob, (r"\bsnow\b",))):
        domains.append("weather")
        tools.append("open_meteo_ensemble")

    if _has_any(
        core_blob,
        (
            r"\bderibit\b",
            r"\bbtc\b",
            r"\bbitcoin\b",
            r"\beth\b",
            r"\bethereum\b",
            r"\bcrypto\b",
            r"\bdefi\b",
            r"\btvl\b",
            r"\bdefillama\b",
            r"\bstablecoin\b",
            r"\bsolana\b",
        ),
    ):
        domains.append("crypto")
        if _has_any(core_blob, (r"\bdefi\b", r"\btvl\b", r"\bdefillama\b")):
            tools.append("defillama_tvl")
        if _has_any(core_blob, (r"\bderibit\b", r"\bbtc\b", r"\bbitcoin\b", r"\beth\b", r"\bethereum\b")):
            tools.append("deribit_options_cdf")

    if _has_any(
        blob,
        (
            r"\bs&p\s*500\b",
            r"\bnasdaq\b",
            r"\bdow\s+jones\b",
            r"\bvix\b",
            r"\bsilver\b",
            r"\bxag\b",
            r"\bgold\b",
            r"\bxau\b",
            r"\btreasury\b",
            r"\bfed\b",
            r"\bfederal reserve\b",
            r"\bcpi\b",
            r"\bgdp\b",
            r"\bfred\b",
            r"\bcrude oil\b",
            r"\bbrent\b",
            r"\bwti\b",
            r"\beur/?usd\b",
            r"\busd/?jpy\b",
            r"\byahoo\s+finance\b",
            r"\bclosing\s+price\b",
            r"\bstock\s+price\b",
            r"\bshare\s+price\b",
            r"\bnvidia\b",
            r"\bnvda\b",
            r"\btesla\b",
            r"\btsla\b",
            r"\baapl\b",
            r"\bmsft\b",
            r"\bamzn\b",
            r"\bgoogl\b",
            r"\btsmc\b",
            r"\bunemployment\b",
            r"\binitial claims\b",
            r"\bpayrolls?\b",
            r"\binflation\b",
            r"\bpce\b",
            r"\bfomc\b",
            r"\bdiscount rate\b",
            r"\bbaker hughes\b",
            r"\brig count\b",
            r"\bnymex\b",
            r"\bcftc\b",
            r"\bretail turnover\b",
            r"\btrade surplus\b",
            r"\breal wage\b",
            r"\bcash dividend\b",
            r"\bgross margin\b",
            r"\bpower demand\b",
        ),
    ):
        domains.append("markets_macro")
        tools.append("market_data_prior")

    if _has_any(
        blob,
        (
            r"\bopenrouter\b",
            r"\banthropic\b",
            r"\bopenai\b",
            r"\bgemini\b",
            r"\bclaude\b",
            r"\blmsys\b",
            r"\blmarena\b",
            r"\barc-agi\b",
            r"\bgithub\b",
            r"\bhuggingface\b",
            r"\barxiv\b",
            r"\bspacex\b",
            r"\bstarship\b",
            r"\bariane\b",
            r"\bfutureeval\b",
        ),
    ):
        domains.append("tech_ai")
        tools.append("primary_source_scrape")

    if _has_any(
        core_blob,
        (
            r"\bnba\b",
            r"\bnfl\b",
            r"\bpremier league\b",
            r"\bfa cup\b",
            r"\bnhl\b",
            r"\bmlb\b",
            r"\bufc\b",
            r"\bfide\b",
            r"\bchampions league\b",
            r"\bworld cup\b",
            r"\bdownhill\b",
            r"\bslalom\b",
            r"\bfis\b",
            r"\bbbl\b",
            r"\bcricket\b",
            r"\batp\b",
            r"\bwta\b",
            r"\bformula 1\b",
            r"\buefa\b",
            r"\bfifa\b",
            r"\bscore in the\b",
            r"\bsixes will be hit\b",
        ),
    ):
        domains.append("sports")
        tools.append("sports_odds_stats")

    if _has_any(
        core_blob,
        (
            r"\bworld health organization\b",
            r"\bcdc\b",
            r"\binfluenza\b",
            r"\bfluview\b",
            r"\bnipah\b",
            r"\boutbreak\b",
            r"\bfda\b",
            r"\busgs\b",
            r"\bearthquake\b",
            r"\bnasa\b",
        ),
    ) or re.search(r"\bWHO\b", core_raw) is not None:
        domains.append("science_health")
        tools.append("primary_source_scrape")

    if not domains:
        domains.append("general")
    if q.question_type in ("binary", "multiple_choice"):
        if "polymarket_prior" not in tools:
            tools.append("polymarket_prior")
        if "kalshi_prior" not in tools:
            tools.append("kalshi_prior")
        if "manifold_prior" not in tools:
            tools.append("manifold_prior")
    elif any(d in domains for d in ("markets_macro", "crypto", "weather", "sports")):
        # Kalshi threshold ladders provide direct CDF priors for numeric/discrete questions
        if "kalshi_prior" not in tools:
            tools.append("kalshi_prior")
    if "web_research" not in tools:
        tools.append("web_research")

    # Bounds summary
    warnings: list[str] = []
    if q.scaling is not None:
        lo_tag = "open" if q.scaling.open_lower_bound else "closed"
        hi_tag = "open" if q.scaling.open_upper_bound else "closed"
        log_tag = f", log(zero={q.scaling.zero_point})" if q.scaling.zero_point is not None else ""
        bounds_summary = (
            f"[{q.scaling.range_min} ({lo_tag}), {q.scaling.range_max} ({hi_tag})], "
            f"cdf_len={q.scaling.cdf_length}{log_tag}"
        )
        if q.scaling.zero_point is not None:
            warnings.append("Log-scaled question: verify grid spacing before setting quantiles")
    elif q.question_type == "multiple_choice":
        bounds_summary = f"{len(q.options)} options: {', '.join(q.options[:6])}"
    elif q.question_type == "binary":
        bounds_summary = "Binary [0.001, 0.999]"
    else:
        bounds_summary = q.question_type

    # Horizon calculation
    resolve_dt = _parse_iso(q.scheduled_resolve_time)
    horizon_days = None
    if resolve_dt is not None:
        horizon_days = (resolve_dt - now_dt).total_seconds() / 86400.0
        if horizon_days < 0:
            warnings.append("Scheduled resolve time is already in the past!")

    if not q.resolution_criteria.strip():
        warnings.append("Empty resolution_criteria (private/unlisted tournament requires METACULUS_TOKEN)")

    urls = tuple(
        dict.fromkeys(
            re.findall(r"https?://[^\s\)\]>\"']+", q.resolution_criteria + " " + q.description)
        )
    )

    return ForecastContract(
        post_id=q.post_id,
        question_id=q.question_id,
        title=q.title,
        question_type=q.question_type,
        domains=tuple(domains),
        suggested_tools=tuple(tools),
        unit=q.unit,
        bounds_summary=bounds_summary,
        horizon_days=horizon_days,
        resolution_urls=urls,
        warnings=tuple(warnings),
    )
