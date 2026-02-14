"""Dynamic hedge ratio tracking for pairs trading using Kalman filter.

This module implements a Kalman filter-based hedge ratio tracker that
estimates the time-varying relationship between two cointegrated assets.
"""

import numpy as np
from filterpy.kalman import KalmanFilter
from typing import Tuple, Optional
import pandas as pd


class DynamicHedgeRatio:
    """Track time-varying hedge ratio between two assets using Kalman filter.
    
    For pairs trading, we model:
        price_y = hedge_ratio * price_x + noise
    
    The hedge ratio evolves over time as a random walk:
        hedge_ratio(t) = hedge_ratio(t-1) + process_noise
    
    This allows the filter to track slow changes in the relationship
    between the two assets while filtering out short-term noise.
    
    Attributes:
        kf: FilterPy KalmanFilter instance
        hedge_ratios: History of hedge ratio estimates
        hedge_ratio_stds: History of hedge ratio standard deviations
        spreads: History of spread values
    """
    
    def __init__(
        self,
        initial_hedge_ratio: float = 1.0,
        process_noise: float = 0.0001,
        measurement_noise: float = 1.0,
    ):
        """Initialize the dynamic hedge ratio tracker.
        
        Args:
            initial_hedge_ratio: Initial estimate of hedge ratio (default: 1.0)
            process_noise: Process noise variance (how much hedge ratio changes per step)
            measurement_noise: Measurement noise variance (spread variance)
        """
        self.process_noise = process_noise
        self.measurement_noise = measurement_noise
        
        # Initialize Kalman filter
        # 1 state dimension (hedge ratio), 1 measurement dimension (price_y)
        self.kf = KalmanFilter(dim_x=1, dim_z=1)
        
        # State vector: hedge ratio
        self.kf.x = np.array([[initial_hedge_ratio]])
        
        # State transition matrix (random walk model)
        self.kf.F = np.array([[1.0]])
        
        # Process noise covariance (hedge ratio evolution)
        self.kf.Q = np.array([[process_noise]])
        
        # Measurement noise covariance
        self.kf.R = np.array([[measurement_noise]])
        
        # Initial state covariance
        self.kf.P = np.array([[1.0]])
        
        # History tracking
        self.hedge_ratios = []
        self.hedge_ratio_stds = []
        self.spreads = []
        self.measurements_x = []
        self.measurements_y = []
        
    def update(self, price_x: float, price_y: float) -> Tuple[float, float, float]:
        """Update hedge ratio estimate with new price observations.
        
        Args:
            price_x: Price of asset X (independent variable)
            price_y: Price of asset Y (dependent variable)
            
        Returns:
            Tuple of (hedge_ratio, hedge_ratio_std, spread)
        """
        # Predict step
        self.kf.predict()
        
        # Measurement matrix (H) depends on current price_x
        # We're measuring: price_y = hedge_ratio * price_x
        self.kf.H = np.array([[price_x]])
        
        # Update with price_y measurement
        self.kf.update(np.array([[price_y]]))
        
        # Extract estimates
        hedge_ratio = float(self.kf.x[0])
        hedge_ratio_std = np.sqrt(float(self.kf.P[0, 0]))
        
        # Calculate spread: price_y - hedge_ratio * price_x
        spread = price_y - hedge_ratio * price_x
        
        # Store history
        self.hedge_ratios.append(hedge_ratio)
        self.hedge_ratio_stds.append(hedge_ratio_std)
        self.spreads.append(spread)
        self.measurements_x.append(price_x)
        self.measurements_y.append(price_y)
        
        return hedge_ratio, hedge_ratio_std, spread
    
    def filter_series(
        self,
        prices_x: np.ndarray,
        prices_y: np.ndarray
    ) -> pd.DataFrame:
        """Filter complete time series to track hedge ratio evolution.
        
        Args:
            prices_x: Price series for asset X
            prices_y: Price series for asset Y
            
        Returns:
            DataFrame with columns: price_x, price_y, hedge_ratio, hedge_ratio_std,
            spread, spread_zscore
        """
        if len(prices_x) != len(prices_y):
            raise ValueError("Price series must have equal length")
        
        results = []
        
        for px, py in zip(prices_x, prices_y):
            hedge_ratio, hr_std, spread = self.update(px, py)
            
            results.append({
                'price_x': px,
                'price_y': py,
                'hedge_ratio': hedge_ratio,
                'hedge_ratio_std': hr_std,
                'spread': spread,
            })
        
        df = pd.DataFrame(results)
        
        # Calculate spread z-score (standardized spread)
        if len(df) > 1:
            spread_mean = df['spread'].expanding().mean()
            spread_std = df['spread'].expanding().std()
            df['spread_zscore'] = (df['spread'] - spread_mean) / spread_std
            df['spread_zscore'] = df['spread_zscore'].fillna(0)
        else:
            df['spread_zscore'] = 0
        
        return df
    
    def get_current_hedge_ratio(self) -> Tuple[float, float]:
        """Get current hedge ratio estimate with uncertainty.
        
        Returns:
            Tuple of (hedge_ratio, hedge_ratio_std)
        """
        hedge_ratio = float(self.kf.x[0])
        hedge_ratio_std = np.sqrt(float(self.kf.P[0, 0]))
        return hedge_ratio, hedge_ratio_std
    
    def get_current_spread(self, price_x: float, price_y: float) -> float:
        """Calculate current spread without updating filter.
        
        Args:
            price_x: Current price of asset X
            price_y: Current price of asset Y
            
        Returns:
            Current spread value
        """
        hedge_ratio, _ = self.get_current_hedge_ratio()
        return price_y - hedge_ratio * price_x
    
    def calculate_spread_zscore(
        self,
        spread: float,
        lookback: Optional[int] = None
    ) -> float:
        """Calculate z-score of current spread.
        
        Args:
            spread: Current spread value
            lookback: Number of periods to use for mean/std (None = all history)
            
        Returns:
            Spread z-score (number of standard deviations from mean)
        """
        if not self.spreads:
            return 0.0
        
        spreads = np.array(self.spreads)
        if lookback is not None and len(spreads) > lookback:
            spreads = spreads[-lookback:]
        
        mean_spread = np.mean(spreads)
        std_spread = np.std(spreads)
        
        if std_spread < 1e-10:
            return 0.0
        
        return float((spread - mean_spread) / std_spread)
    
    def adapt_process_noise(self, factor: float) -> None:
        """Adapt the process noise based on market conditions.
        
        Args:
            factor: Multiplicative factor to adjust process noise
                   factor > 1: More responsive to changes
                   factor < 1: More stable (resistant to noise)
        """
        self.process_noise *= factor
        self.kf.Q = np.array([[self.process_noise]])
    
    def reset(self, initial_hedge_ratio: float = 1.0) -> None:
        """Reset the tracker to a new initial state.
        
        Args:
            initial_hedge_ratio: New initial hedge ratio estimate
        """
        self.kf.x = np.array([[initial_hedge_ratio]])
        self.kf.P = np.array([[1.0]])
        self.hedge_ratios = []
        self.hedge_ratio_stds = []
        self.spreads = []
        self.measurements_x = []
        self.measurements_y = []
    
    def compare_with_ols(
        self,
        window: Optional[int] = None
    ) -> Tuple[float, float]:
        """Compare Kalman estimate with OLS regression.
        
        Args:
            window: Window size for rolling OLS (None = all history)
            
        Returns:
            Tuple of (kalman_hedge_ratio, ols_hedge_ratio)
        """
        if not self.measurements_x:
            return 0.0, 0.0
        
        # Get data
        x = np.array(self.measurements_x)
        y = np.array(self.measurements_y)
        
        if window is not None and len(x) > window:
            x = x[-window:]
            y = y[-window:]
        
        # OLS regression: y = beta * x
        # beta = (X^T X)^-1 X^T y
        # For simple regression: beta = sum(x*y) / sum(x^2)
        ols_hedge_ratio = np.sum(x * y) / np.sum(x * x)
        
        kalman_hedge_ratio = float(self.kf.x[0])
        
        return kalman_hedge_ratio, ols_hedge_ratio


def estimate_hedge_ratio_ols(
    prices_x: np.ndarray,
    prices_y: np.ndarray
) -> float:
    """Estimate hedge ratio using ordinary least squares.
    
    Args:
        prices_x: Price series for asset X
        prices_y: Price series for asset Y
        
    Returns:
        OLS hedge ratio estimate
    """
    return float(np.sum(prices_x * prices_y) / np.sum(prices_x * prices_x))


def calculate_spread(
    prices_x: np.ndarray,
    prices_y: np.ndarray,
    hedge_ratio: float
) -> np.ndarray:
    """Calculate spread series given prices and hedge ratio.
    
    Args:
        prices_x: Price series for asset X
        prices_y: Price series for asset Y
        hedge_ratio: Hedge ratio (beta)
        
    Returns:
        Spread series: price_y - hedge_ratio * price_x
    """
    return prices_y - hedge_ratio * prices_x
