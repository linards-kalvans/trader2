# Trader2 Research Notebooks Guide

This guide helps you explore the implemented algorithms on real EUR cryptocurrency data.

## 📊 Available Data

**Downloaded:** 20 EUR pairs, 3 timeframes (1h, 4h, 1d), 6 months of history
- Date range: August 2025 - February 2026
- Pairs: BTCEUR, ETHEUR, BNBEUR, SOLEUR, XRPEUR, ADAEUR, DOGEEUR, AVAXEUR, DOTEUR, LINKEUR, ATOMEUR, LTCEUR, MATICEUR, XLMEUR, VETEUR, ICPEUR
- Storage: Parquet format with DuckDB query support

## 📚 Notebook Organization

### Phase 1: Data Exploration
**Directory:** `01_data_exploration/`

1. **01_binance_data_fetch.ipynb**
   - Data fetching demonstration
   - DuckDB query examples
   - Data quality analysis
   - Basic price visualizations

### Phase 2: Cointegration Analysis
**Directory:** `02_cointegration/`

1. **01_pair_selection.ipynb** ⭐ NEW
   - Screen all pairs for cointegration
   - Calculate hedge ratios and spread statistics
   - Measure mean reversion (half-life)
   - Rank pairs by trading potential
   - Rolling cointegration stability analysis

### Phase 3: Kalman Filter Research
**Directory:** `03_kalman_filter/`

1. **01_kalman_basics.ipynb** ⭐ NEW
   - Apply Kalman filter to BTC/EUR prices
   - Compare with moving averages (SMA, EMA)
   - Explore noise parameter tuning
   - Demonstrate adaptive behavior
   - Velocity (trend) tracking

2. **02_hedge_ratio_tracking.ipynb** ⭐ NEW
   - Dynamic hedge ratio tracking for BTC/ETH
   - Compare Kalman vs rolling OLS
   - Calculate and visualize spread
   - Identify trading signals (z-score)
   - Spread distribution analysis

### Phase 4: MESA Analysis
**Directory:** `04_mesa_analysis/`

1. **01_mesa_basics.ipynb** ⭐ NEW
   - MESA cycle detection on real data
   - Market regime classification
   - MESA sine wave indicator
   - MESA Adaptive Moving Average (MAMA)
   - Cycle period vs volatility analysis

2. **02_adaptive_kalman_integration.ipynb** ⭐ NEW ⭐ KEY INNOVATION
   - Integrate MESA cycle detection with Kalman filter
   - Adaptive parameter tuning based on market cycles
   - Compare fixed vs adaptive Kalman filtering
   - Regime-specific performance analysis
   - Demonstrates the meta-adaptive system

## 🚀 Getting Started

### 1. Launch Jupyter in VS Code
The notebooks are designed to work with VS Code's Jupyter extension:
- Open any `.ipynb` file
- VS Code will automatically activate the Jupyter interface
- Select the Python interpreter: `.venv/bin/python`
- Run cells interactively

### 2. Recommended Exploration Order

**For Beginners:**
1. Start with `01_data_exploration/01_binance_data_fetch.ipynb`
2. Explore `03_kalman_filter/01_kalman_basics.ipynb`
3. Check `04_mesa_analysis/01_mesa_basics.ipynb`
4. **Key Innovation:** `04_mesa_analysis/02_adaptive_kalman_integration.ipynb`

**For Pairs Trading:**
1. `02_cointegration/01_pair_selection.ipynb`
2. `03_kalman_filter/02_hedge_ratio_tracking.ipynb`
3. Apply to strategy development (Phase 4)

**For Understanding the Core Innovation:**
Go directly to `04_mesa_analysis/02_adaptive_kalman_integration.ipynb` - this shows how MESA cycle detection automatically tunes Kalman filter parameters for different market regimes.

## 🔬 What Each Notebook Demonstrates

### Kalman Filter Notebooks
- **Smooth tracking** of noisy crypto prices
- **Velocity estimation** for trend identification
- **Lower lag** than traditional moving averages
- **Uncertainty quantification** with confidence intervals
- **Adaptive noise** responds to market conditions

### MESA Notebooks
- **Cycle period detection** (short, medium, long cycles)
- **Market regime classification** (choppy, cycling, ranging, trending)
- **Adaptive indicators** that adjust to detected cycles
- **Cycle stability** analysis over time

### Integration Notebook (KEY)
- **MESA → Kalman pipeline**: Cycles tune filter parameters
- **Short cycles** (fast markets) → High noise (responsive tracking)
- **Long cycles** (trending markets) → Low noise (smooth tracking)
- **Performance comparison**: Adaptive beats fixed-parameter filters
- **Regime-specific optimization**: Different strategies for different conditions

### Cointegration Notebooks
- **Pair screening** across all EUR pairs
- **Statistical testing** (Engle-Granger, ADF)
- **Half-life analysis** for mean reversion speed
- **Rolling cointegration** for relationship stability
- **Spread analysis** and trading signals

## 💡 Key Insights to Discover

1. **Kalman filters are superior to MAs** for crypto price tracking
2. **MESA detects real market cycles** that vary from 10-100+ hours
3. **Adaptive parameters outperform fixed** across all regimes
4. **BTC/ETH shows high correlation** but cointegration varies
5. **Dynamic hedge ratios** are essential (static OLS is insufficient)

## 🎯 Next Steps After Notebooks

Once you've explored the algorithms:
1. **Phase 4:** Develop trading strategies using these insights
2. **Phase 5:** Build backtesting engine and test strategies
3. **Production:** Deploy live trading with paper trading first

## 📝 Tips for Exploration

- **Modify parameters:** Try different noise levels, cycle ranges, thresholds
- **Test different pairs:** Change from BTC/ETH to other combinations
- **Adjust timeframes:** Try 4h or 1d instead of 1h
- **Experiment with windows:** Change rolling window sizes
- **Create visualizations:** Add your own plots and analysis

## 🐛 Troubleshooting

**Kernel not found:**
- Ensure virtual environment is activated: `source .venv/bin/activate`
- Select kernel: `.venv/bin/python` in VS Code

**Data not found:**
- Run the data download script first: `python scripts/fetch_historical_data.py`
- Check `data/raw/binance/` directory exists

**Import errors:**
- Install package in development mode: `uv pip install -e .`
- Restart Jupyter kernel

**Plots not showing:**
- Ensure `%matplotlib inline` is in the first cell
- Try `plt.show()` after plot commands

## 📚 Further Reading

- **Kalman Filters:** "Kalman and Bayesian Filters in Python" by Roger Labbe
- **MESA:** "Cycle Analytics for Traders" by John Ehlers
- **Pairs Trading:** "Pairs Trading: Quantitative Methods and Analysis" by Ganapathy Vidyamurthy
- **Cointegration:** "Analysis of Integrated and Cointegrated Time Series with R" by Pfaff

---

**Status:** ✅ All notebooks ready for exploration
**Data:** ✅ 6 months of EUR data downloaded
**Phase:** Ready for Phase 4 (Strategy Development)
