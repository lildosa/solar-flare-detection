# Solar Flare Forecast Prototype

A prototype system demonstrating solar active region (AR) flare forecasting for **M- or X-class flares within the next 24 hours**, powered by SDO/HMI (SHARP) magnetic parameters and deep learning models.

> **Disclaimer**: This is a prototype/demonstrator built for research and demonstration purposes. It is not an operational forecasting service.

## Repository Structure

```
solar-flare-forecast/
  AGENTS.md                   # Instructions and task contracts
  PRD_Solar_Flare_Forecast_Prototype.md # Product requirements
  PROGRESS.md                 # Running task log
  configs/                    # YAML configurations
  data/                       # Raw, interim, and processed data (gitignored)
  artifacts/                  # Checkpoints, metrics, and figures (gitignored)
  src/solarflare/             # Core library
  scripts/                    # CLI scripts for dataset building, training, eval
  tests/                      # Pytest unit and integration tests
```

## Quick Start

1. Set up the environment:
   ```bash
   make setup
   ```

2. Run tests and linting:
   ```bash
   make test
   make lint
   ```
