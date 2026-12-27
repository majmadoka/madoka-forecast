# madoka-forecast

An open-source autonomous probabilistic forecasting agent and epistemic calibration workbench built for **Metaculus MiniBench** and the **Spring 2027 FutureEval Bot Tournament** (`spring-futureeval-2027`).

## Philosophy

Empirical post-mortems of top Metaculus bots show that baroque multi-agent debate chains underperform simple, well-grounded pipelines. Accuracy is gated by:

1. **Primary-source quantitative data** (e.g., 80-member physical weather ensembles, live options-implied risk-neutral distributions, live APIs) rather than text-only guessing.
2. **Strict semantic contract parsing** (locking down units, timezones, open/closed bounds, and exact resolution sources before forecasting).
3. **Tail-safe mathematical CDF construction** (monotone, strictly stepped, fat-tailed, zero-explosion under proper log scoring).
4. **Honest pastcasting & calibration audits** on resolved questions before live tournament deployment.

## Architecture (v0.1)

- `src/madoka_forecast/cdf.py` — Pure-stdlib Metaculus 201-point / discrete CDF builder, strict API validator, and exact Brier / Log / Baseline scoring functions.
- `src/madoka_forecast/tools/weather.py` — Zero-key Open-Meteo multi-model ensemble fetcher (ECMWF IFS 0.25 + GFS Seamless, covering both surface & 850 hPa pressure-level questions).
- `src/madoka_forecast/tools/deribit.py` — Zero-key Deribit live options chain extractor using Breeden-Litzenberger finite differences + Pool Adjacent Violators isotonic smoothing to recover market-implied settlement CDFs.

## License

MIT
