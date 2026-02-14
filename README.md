# Trader2 - Crypto Trading Bot

A sophisticated crypto trading bot leveraging **Kalman filters** and **MESA (Maximum Entropy Spectral Analysis)** for adaptive trading strategies.

**Currency:** EUR-based trading pairs (configurable to USDT/USD)

## Features

- **Dual Trading Modes:**
  - Solo trading: Individual asset trading with adaptive parameters
  - Pairs trading: Statistical arbitrage on cointegrated pairs

- **Core Algorithms:**
  - Kalman Filter for dynamic state estimation and trend tracking
  - MESA for cycle detection and adaptive parameter tuning
  - Cointegration analysis for pair selection

- **Production-Ready Architecture:**
  - Modular layered design
  - Event-driven backtesting engine
  - Comprehensive risk management
  - DuckDB + Parquet for efficient data storage

## Setup

### Prerequisites

- Python 3.13+
- [uv](https://github.com/astral-sh/uv) package manager

### Installation

1. Install dependencies:
```bash
uv sync
```

2. Activate virtual environment:
```bash
source .venv/bin/activate
```

3. Verify installation:
```bash
python -c "import trader2; print('Success!')"
```

## Configuration

Configuration files are in `config/`:
- `default.yaml` - General settings
- `risk.yaml` - Risk management parameters
- `strategies/` - Strategy-specific configs

**Important:** Never commit API keys! Use environment variables.

## Development

```bash
# Run tests
pytest

# Format code
black src/ tests/

# Lint code
ruff check src/ tests/
```

## Documentation

- Implementation Plan: `~/.claude/plans/elegant-sniffing-blossom.md`
