# madoka-forecast

An open-source autonomous probabilistic forecasting agent (`madoka`, Metaculus Bot UID `#318509`) and epistemic calibration workbench built for **Metaculus MiniBench** and the **Spring 2027 FutureEval Bot Tournament** (`spring-futureeval-2027`).

## Philosophy

Empirical post-mortems of top Metaculus bots show that baroque multi-agent debate chains underperform simple, well-grounded pipelines. Accuracy is gated by:

1. **Primary-source quantitative data** (80-member physical weather ensembles, live options-implied risk-neutral distributions, direct resolution-source scraping, cross-market priors) rather than text-only guessing.
2. **Strict semantic contract parsing** (locking down units, timezones, open/closed bounds, and exact resolution sources before forecasting).
3. **Tail-safe mathematical CDF construction & ensembling** (monotone, strictly stepped, fat-tailed, log-odds binary pooling, linear CDF pooling, zero-explosion under proper log scoring).
4. **Honest zero-leakage forward shadow forecasting & post-resolution calibration audits**.

## Architecture (v0.5)

- `src/madoka_forecast/cdf.py` — Pure-stdlib Metaculus 201-point / discrete CDF builder using exact closed-form Student-t (`df=5`) latent-space Fritsch-Carlson monotone cubic Hermite splines (`t5-PCHIP`) in native Metaculus linear/log-shifted scaling coordinates (+0.15 nats mean proper log-score uplift across 9 Monte Carlo regimes vs value-space piecewise-linear), strict API validator, and exact full-type proper scoring rules (Binary Brier/Log/Baseline, Multiple-Choice Log/Baseline, Continuous/Discrete Log/Baseline).
- `src/madoka_forecast/metaculus.py` — Typed Metaculus API client with shared jittered TLS/HTTP + `Retry-After` 429 retry, `my_forecasts` idempotency & official `score_data` extraction, and all 4 question types (`binary`, `multiple_choice`, `numeric`, `discrete`).
- `src/madoka_forecast/contract.py` — Word-boundary Semantic Contract Extractor & quantitative tool router.
- `src/madoka_forecast/runner.py` — Autonomous 0%-HITL forecasting pipeline with concurrent multi-pass reasoning (`ThreadPoolExecutor`), log-odds binary pooling, and linear CDF pooling.
- `src/madoka_forecast/scorecard.py` — Rate-limit-safe live tournament scorecard auditor combining Metaculus official `spot_peer_score` / `spot_baseline_score` with local proper scoring cross-checks across question types.
- `src/madoka_forecast/journal.py` — Tamper-evident forward shadow forecast journal (`data/shadow_forecasts.jsonl`) & automated resolution auditor.
- `src/madoka_forecast/tools/`:
  - `_http.py` — Shared zero-dependency HTTP client with exponential jittered retries + `Retry-After` handling on 429 / TLS EOF / transient 5xx / timeout errors.
  - `weather.py` — Zero-key Open-Meteo multi-model ensemble fetcher (50 ECMWF IFS 0.25 + 30 GFS = 80 members; surface & 850 hPa pressure levels).
  - `deribit.py` — Zero-key Deribit live options chain extractor (Breeden-Litzenberger finite differences + Pool Adjacent Violators isotonic smoothing + nearest-expiry auto-matching & quantile inversion).
  - `markets.py` — Zero-key Yahoo Finance v8 spot/volatility/fat-tailed log-normal horizon model (equities, indices, Treasury yields, commodities, FX) + official FRED CSV macro series fetcher.
  - `defillama.py` — Zero-key DeFiLlama chain/protocol TVL & realized volatility horizon prior fetcher.
  - `polymarket.py` — Zero-key Polymarket Gamma API cross-market prior fetcher + entity-first stopword-stripped query extraction and token-recall relevance filtering.
  - `kalshi.py` — Zero-key Kalshi CFTC-regulated prediction market prior fetcher (semantic series search, tight bid-ask midpoint pricing, multi-threshold CDF ladders for macro/crypto/weather/sports).
  - `manifold.py` — Zero-key Manifold Markets cross-market prior fetcher with unique-bettor and liquidity quality floors.
  - `web.py` — Safe, bounded primary-source HTML-to-text scraper.

## Quickstart

```bash
# Check bot identity (reads METACULUS_TOKEN from .env)
PYTHONPATH=src python3 -m madoka_forecast.cli me

# Inspect any Metaculus post's semantic contract
PYTHONPATH=src python3 -m madoka_forecast.cli inspect 47325

# Query 80-member ECMWF+GFS ensemble weather
PYTHONPATH=src python3 -m madoka_forecast.cli weather --lat 41.65 --lon 12.45 --var temperature_850hPa --time 2026-12-28T12:00 --lt 0

# Extract live Deribit BTC options-implied distribution (explicit or nearest expiry)
PYTHONPATH=src python3 -m madoka_forecast.cli deribit --currency BTC --nearest-date 2027-01-29

# Query CFTC-regulated Kalshi / Polymarket / Manifold cross-market priors (zero API key)
PYTHONPATH=src python3 -m madoka_forecast.cli kalshi "Fed decision" --limit 2
PYTHONPATH=src python3 -m madoka_forecast.cli manifold "Federal Reserve" --limit 3

# Query Yahoo Finance spot, realized volatility & calibrated horizon quantiles
PYTHONPATH=src python3 -m madoka_forecast.cli market --ticker NVDA --days 30 --above 160

# Query official FRED macro series CSV (zero API key)
PYTHONPATH=src python3 -m madoka_forecast.cli fred --series DFF

# Dry-run poll of active bot tournaments (pass --live to submit)
PYTHONPATH=src python3 -m madoka_forecast.cli poll --tournaments minibench,spring-futureeval-2027

# Audit forward shadow forecasts against Metaculus resolutions
PYTHONPATH=src python3 -m madoka_forecast.cli audit

# Run rate-limit-safe live tournament scorecard across submitted posts
PYTHONPATH=src python3 -m madoka_forecast.cli scorecard --limit 10 --delay 0.35
```

## License

MIT
