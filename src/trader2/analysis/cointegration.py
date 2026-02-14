"""Cointegration analysis for pairs trading.

This module provides tools for testing cointegration between asset pairs
and calculating key metrics for pairs trading strategies.
"""

import numpy as np
import pandas as pd
from typing import Tuple, List, Optional, Dict
from statsmodels.tsa.stattools import coint, adfuller
from statsmodels.regression.linear_model import OLS


def engle_granger_test(
    prices_x: np.ndarray,
    prices_y: np.ndarray
) -> Tuple[float, float, np.ndarray]:
    """Perform Engle-Granger cointegration test.
    
    Tests the null hypothesis that two series are not cointegrated.
    Lower p-value indicates stronger evidence of cointegration.
    
    Args:
        prices_x: Price series for asset X
        prices_y: Price series for asset Y
        
    Returns:
        Tuple of (test_statistic, p_value, critical_values)
    """
    # Use statsmodels coint function
    test_stat, p_value, crit_values = coint(prices_x, prices_y)
    
    return float(test_stat), float(p_value), crit_values


def calculate_hedge_ratio_ols(
    prices_x: np.ndarray,
    prices_y: np.ndarray
) -> Tuple[float, float, float]:
    """Calculate hedge ratio using OLS regression.
    
    Regresses price_y on price_x to find optimal hedge ratio.
    
    Args:
        prices_x: Price series for asset X (independent variable)
        prices_y: Price series for asset Y (dependent variable)
        
    Returns:
        Tuple of (hedge_ratio, intercept, r_squared)
    """
    # Reshape for OLS
    X = prices_x.reshape(-1, 1)
    y = prices_y
    
    # Fit OLS regression
    model = OLS(y, X).fit()
    
    hedge_ratio = float(model.params[0])
    intercept = 0.0  # No intercept in our formulation
    r_squared = float(model.rsquared)
    
    return hedge_ratio, intercept, r_squared


def calculate_spread(
    prices_x: np.ndarray,
    prices_y: np.ndarray,
    hedge_ratio: Optional[float] = None
) -> np.ndarray:
    """Calculate spread between two price series.
    
    Args:
        prices_x: Price series for asset X
        prices_y: Price series for asset Y
        hedge_ratio: Hedge ratio (if None, calculated using OLS)
        
    Returns:
        Spread series: price_y - hedge_ratio * price_x
    """
    if hedge_ratio is None:
        hedge_ratio, _, _ = calculate_hedge_ratio_ols(prices_x, prices_y)
    
    spread = prices_y - hedge_ratio * prices_x
    return spread


def calculate_half_life(spread: np.ndarray) -> float:
    """Calculate half-life of mean reversion for a spread.
    
    The half-life is the expected number of periods for the spread to
    revert halfway to its mean. This is a key metric for pairs trading:
    - Low half-life (< 10): Fast mean reversion, good for pairs trading
    - High half-life (> 50): Slow mean reversion, poor for pairs trading
    
    Args:
        spread: Spread time series
        
    Returns:
        Half-life in number of periods
    """
    # Calculate lagged spread
    spread_lag = spread[:-1]
    spread_diff = np.diff(spread)
    
    # Regression: spread_diff = alpha + beta * spread_lag
    X = spread_lag.reshape(-1, 1)
    y = spread_diff
    
    model = OLS(y, X).fit()
    beta = model.params[0]
    
    # Half-life = -log(2) / log(1 + beta)
    # For small beta: half-life ≈ -log(2) / beta
    if beta >= 0 or beta <= -2:
        # No mean reversion or explosive
        return float('inf')
    
    half_life = -np.log(2) / np.log(1 + beta)
    
    return float(half_life)


def adf_test(series: np.ndarray) -> Tuple[float, float]:
    """Perform Augmented Dickey-Fuller test for stationarity.
    
    Tests the null hypothesis that the series has a unit root (non-stationary).
    Lower p-value indicates the series is stationary.
    
    Args:
        series: Time series to test
        
    Returns:
        Tuple of (test_statistic, p_value)
    """
    result = adfuller(series, autolag='AIC')
    test_stat = float(result[0])
    p_value = float(result[1])
    
    return test_stat, p_value


def test_pair_cointegration(
    prices_x: np.ndarray,
    prices_y: np.ndarray,
    symbol_x: str = "X",
    symbol_y: str = "Y"
) -> Dict[str, float]:
    """Comprehensive cointegration test for a pair.
    
    Args:
        prices_x: Price series for asset X
        prices_y: Price series for asset Y
        symbol_x: Symbol name for asset X
        symbol_y: Symbol name for asset Y
        
    Returns:
        Dictionary with test results
    """
    # Engle-Granger test
    eg_stat, eg_pvalue, _ = engle_granger_test(prices_x, prices_y)
    
    # Calculate hedge ratio and spread
    hedge_ratio, _, r_squared = calculate_hedge_ratio_ols(prices_x, prices_y)
    spread = calculate_spread(prices_x, prices_y, hedge_ratio)
    
    # ADF test on spread
    adf_stat, adf_pvalue = adf_test(spread)
    
    # Half-life of mean reversion
    half_life = calculate_half_life(spread)
    
    # Spread statistics
    spread_mean = float(np.mean(spread))
    spread_std = float(np.std(spread))
    
    # Correlation
    correlation = float(np.corrcoef(prices_x, prices_y)[0, 1])
    
    return {
        'symbol_x': symbol_x,
        'symbol_y': symbol_y,
        'hedge_ratio': hedge_ratio,
        'correlation': correlation,
        'r_squared': r_squared,
        'eg_statistic': eg_stat,
        'eg_pvalue': eg_pvalue,
        'adf_statistic': adf_stat,
        'adf_pvalue': adf_pvalue,
        'half_life': half_life,
        'spread_mean': spread_mean,
        'spread_std': spread_std,
        'cointegrated': eg_pvalue < 0.05 and half_life < 50,
    }


def screen_pairs(
    prices_df: pd.DataFrame,
    max_pvalue: float = 0.05,
    max_half_life: float = 50,
    min_correlation: float = 0.5
) -> pd.DataFrame:
    """Screen all possible pairs for cointegration.
    
    Args:
        prices_df: DataFrame with price series (columns = symbols, index = time)
        max_pvalue: Maximum p-value for cointegration
        max_half_life: Maximum half-life for mean reversion
        min_correlation: Minimum correlation between pairs
        
    Returns:
        DataFrame with cointegration test results, sorted by half-life
    """
    symbols = prices_df.columns.tolist()
    results = []
    
    # Test all pairs
    for i, symbol_x in enumerate(symbols):
        for symbol_y in symbols[i+1:]:
            # Get price series
            prices_x = prices_df[symbol_x].values
            prices_y = prices_df[symbol_y].values
            
            # Remove NaN values
            mask = ~(np.isnan(prices_x) | np.isnan(prices_y))
            prices_x = prices_x[mask]
            prices_y = prices_y[mask]
            
            if len(prices_x) < 50:
                continue  # Need sufficient data
            
            # Test cointegration
            result = test_pair_cointegration(prices_x, prices_y, symbol_x, symbol_y)
            results.append(result)
    
    # Convert to DataFrame
    results_df = pd.DataFrame(results)
    
    # Filter by criteria
    filtered = results_df[
        (results_df['eg_pvalue'] < max_pvalue) &
        (results_df['half_life'] < max_half_life) &
        (results_df['half_life'] > 1) &  # Exclude too-fast reversion
        (results_df['correlation'].abs() > min_correlation)
    ].copy()
    
    # Sort by half-life (lower is better for trading)
    filtered = filtered.sort_values('half_life')
    
    return filtered


def rolling_cointegration(
    prices_x: np.ndarray,
    prices_y: np.ndarray,
    window: int = 90
) -> pd.DataFrame:
    """Calculate rolling cointegration metrics.
    
    Useful for assessing stability of cointegration relationship over time.
    
    Args:
        prices_x: Price series for asset X
        prices_y: Price series for asset Y
        window: Rolling window size
        
    Returns:
        DataFrame with rolling metrics
    """
    n = len(prices_x)
    results = []
    
    for i in range(window, n):
        # Get window
        px_window = prices_x[i-window:i]
        py_window = prices_y[i-window:i]
        
        # Calculate metrics
        _, pvalue, _ = engle_granger_test(px_window, py_window)
        hedge_ratio, _, _ = calculate_hedge_ratio_ols(px_window, py_window)
        spread = calculate_spread(px_window, py_window, hedge_ratio)
        half_life = calculate_half_life(spread)
        
        results.append({
            'index': i,
            'pvalue': pvalue,
            'hedge_ratio': hedge_ratio,
            'half_life': half_life,
            'cointegrated': pvalue < 0.05,
        })
    
    return pd.DataFrame(results)


def calculate_optimal_entry_exit(
    spread: np.ndarray,
    entry_zscore: float = 2.0,
    exit_zscore: float = 0.5
) -> Tuple[float, float]:
    """Calculate optimal entry and exit levels for spread trading.
    
    Args:
        spread: Spread time series
        entry_zscore: Z-score threshold for entry (default: 2.0)
        exit_zscore: Z-score threshold for exit (default: 0.5)
        
    Returns:
        Tuple of (entry_level, exit_level) in absolute spread units
    """
    spread_mean = np.mean(spread)
    spread_std = np.std(spread)
    
    entry_level = spread_mean + entry_zscore * spread_std
    exit_level = spread_mean + exit_zscore * spread_std
    
    return float(entry_level), float(exit_level)
