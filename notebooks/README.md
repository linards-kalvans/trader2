# Trader2 Notebooks

This directory contains Jupyter notebooks for research, analysis, and strategy development.

## Directory Structure

- **01_data_exploration/** - Data fetching, storage, and quality analysis
- **02_cointegration/** - Pair selection and cointegration testing
- **03_kalman_filter/** - Kalman filter research and applications
- **04_mesa_analysis/** - MESA cycle detection and adaptive parameters
- **05_strategy_development/** - Trading strategy development
- **06_backtesting/** - Strategy backtesting and performance analysis

## Getting Started

1. Ensure virtual environment is activated:
   ```bash
   source .venv/bin/activate
   ```

2. Start Jupyter in VS Code or launch JupyterLab:
   ```bash
   jupyter lab
   ```

3. Open notebooks in order to follow the research progression

## Implemented Features (Phase 1-3)

### Phase 1: Foundation ✓
- Project structure and dependencies
- Configuration management
- Logging system

### Phase 2: Data Infrastructure ✓
- Binance data fetching (EUR pairs)
- Parquet storage with DuckDB
- Data preprocessing and validation
- Notebook: `01_data_exploration/01_binance_data_fetch.ipynb`

### Phase 3: Core Analysis Algorithms ✓
- **Kalman Filter**: Adaptive state estimation with dynamic noise parameters
- **MESA**: Cycle detection using Ehlers indicators
- **Cointegration**: Pair selection and spread analysis
- **Adaptive Integration**: MESA-driven Kalman parameter tuning

## Next Steps (Phase 4-5)

- **Phase 4**: Strategy implementation (solo and pairs trading)
- **Phase 5**: Backtesting engine and risk management
