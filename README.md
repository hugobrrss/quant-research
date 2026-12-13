# Quant Research

This repo is an independent, production-grade pipeline for systematic quantitative investing. Everything is built around the Interactive Brokers API and deployed on a cloud server.

This is a personal project to give me hands-on experience on quantitative research and quantitative investing. The data pipeline and the supporting
infrastructure are the mature part of the project, already live and running.  
The modelling, strategy, and execution layers are currently under development.

## Status
**Complete**
- Data pipeline: automated fetching, validation, cleaning, and feature engineering
  for about 1000-ticker equity universe via the IB API, with a weekly incremental update.
- The universe tracks the constituents of the Russell 1000, which are fetched weekly from an ETF-replicating fund.  
- Infrastructure: headless IB Gateway on a Linux cloud server (systemd-supervised,
  auto-login), a scheduled pipeline timer, a gateway healthcheck with Telegram
  alerting and auto-restart. 


**In progress**
- Execution: Order management,
  position tracking, and a live paper-trading layer under development.
- First strategy: sector-neutral cross-sectional equity momentum strategy (first-pass, intentionally simple to get things rolling).

**Planned**
- Additional strategies (managed futures, systematic global macro).

## Deployment
Infrastructure runs on a Linux cloud server. IB Gateway runs headless under `Xvfb`, and is updated only manually. Login is automated with IBC: the Gateway restarts daily without re-logging and the weekly full login is handled automatically. The pipeline is supervised by `systemd`: Xvfb and the Gateway start at boot and restart on crash, a timer runs the data pipeline every Friday after the US close, and a failed run sends a Telegram alert. A healthcheck on the API runs every ten minutes and alerts via Telegram after three consecutive failures before restarting the Gateway.

## Project Structure

```
quant-research/
├── config/ # YAML universes
├── data/
│ ├── research/ # full-history research datasets (gitignored)
│ ├── production/ # rolling 2-year production dataset (gitignored)
│ └── universe/ # weekly Russell 1000 membership snapshots + raw iShares holdings (gitignored)
├── notebooks/ # research and exploration (gitignored)
├── src/
│ ├── paths.py  # single source of paths
│ ├── data_pipelines/ # fetchers, validators, feature engineering, runners
│ ├── models/ # exploratory return-prediction models
│ ├── strategies/ # strategy logic (in development)
│ └── execution/ # IB connection, gateway healthcheck, notifications
├── tests/
├── requirements.txt
├── requirements-dev.txt
└── .env # secrets, gitignored         
```



