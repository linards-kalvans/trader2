"""Data preprocessing and validation for OHLCV data.

This module provides utilities for cleaning, validating, and transforming
time-series market data.
"""

from typing import Optional, Tuple, List
import numpy as np
import pandas as pd
from loguru import logger


class DataPreprocessor:
    """Preprocess and validate OHLCV data.
    
    Features:
    - Remove duplicates
    - Fill missing candles
    - Validate OHLC relationships
    - Detect and handle outliers
    - Calculate returns
    """
    
    def __init__(self, strict_validation: bool = True):
        """Initialize preprocessor.
        
        Args:
            strict_validation: If True, raise errors on validation failures
        """
        self.strict_validation = strict_validation
    
    def clean_ohlcv(self, df: pd.DataFrame) -> pd.DataFrame:
        """Clean OHLCV data by removing duplicates and invalid rows.
        
        Args:
            df: DataFrame with OHLCV data
            
        Returns:
            Cleaned DataFrame
        """
        original_len = len(df)
        
        # Remove duplicate timestamps
        df = df[~df.index.duplicated(keep='first')]
        
        # Remove rows with NaN values
        df = df.dropna()
        
        # Remove rows where volume is 0 (usually indicates missing data)
        if 'volume' in df.columns:
            df = df[df['volume'] > 0]
        
        removed = original_len - len(df)
        if removed > 0:
            logger.info(f"Removed {removed} invalid/duplicate rows")
        
        return df
    
    def validate_ohlc(self, df: pd.DataFrame) -> Tuple[bool, List[str]]:
        """Validate OHLC relationships.
        
        Checks:
        - High >= Open, Close, Low
        - Low <= Open, Close, High
        - All prices > 0
        
        Args:
            df: DataFrame with OHLCV data
            
        Returns:
            Tuple of (is_valid, list of error messages)
        """
        errors = []
        
        # Check for required columns
        required_cols = ['open', 'high', 'low', 'close']
        missing_cols = [col for col in required_cols if col not in df.columns]
        if missing_cols:
            errors.append(f"Missing required columns: {missing_cols}")
            return False, errors
        
        # Check positive prices
        for col in required_cols:
            if (df[col] <= 0).any():
                count = (df[col] <= 0).sum()
                errors.append(f"Found {count} non-positive values in {col}")
        
        # Check high >= low
        invalid_high_low = df['high'] < df['low']
        if invalid_high_low.any():
            count = invalid_high_low.sum()
            errors.append(f"Found {count} candles where high < low")
        
        # Check high >= open
        invalid_high_open = df['high'] < df['open']
        if invalid_high_open.any():
            count = invalid_high_open.sum()
            errors.append(f"Found {count} candles where high < open")
        
        # Check high >= close
        invalid_high_close = df['high'] < df['close']
        if invalid_high_close.any():
            count = invalid_high_close.sum()
            errors.append(f"Found {count} candles where high < close")
        
        # Check low <= open
        invalid_low_open = df['low'] > df['open']
        if invalid_low_open.any():
            count = invalid_low_open.sum()
            errors.append(f"Found {count} candles where low > open")
        
        # Check low <= close
        invalid_low_close = df['low'] > df['close']
        if invalid_low_close.any():
            count = invalid_low_close.sum()
            errors.append(f"Found {count} candles where low > close")
        
        is_valid = len(errors) == 0
        
        if not is_valid:
            logger.warning(f"OHLC validation failed: {'; '.join(errors)}")
            if self.strict_validation:
                raise ValueError(f"OHLC validation failed: {'; '.join(errors)}")
        else:
            logger.debug("OHLC validation passed")
        
        return is_valid, errors
    
    def fill_missing_candles(
        self,
        df: pd.DataFrame,
        timeframe: str,
        method: str = 'forward',
    ) -> pd.DataFrame:
        """Fill missing candles in time series.
        
        Args:
            df: DataFrame with OHLCV data
            timeframe: Timeframe (e.g., '5m', '1h')
            method: Fill method ('forward', 'interpolate', 'zero')
            
        Returns:
            DataFrame with filled missing candles
        """
        # Map timeframe to pandas frequency
        freq_map = {
            '1m': '1min',
            '3m': '3min',
            '5m': '5min',
            '15m': '15min',
            '30m': '30min',
            '1h': '1H',
            '2h': '2H',
            '4h': '4H',
            '6h': '6H',
            '8h': '8H',
            '12h': '12H',
            '1d': '1D',
            '3d': '3D',
            '1w': '1W',
            '1M': '1MS',
        }
        
        if timeframe not in freq_map:
            logger.warning(f"Unknown timeframe '{timeframe}', skipping fill")
            return df
        
        freq = freq_map[timeframe]
        
        # Create complete datetime index
        full_index = pd.date_range(
            start=df.index.min(),
            end=df.index.max(),
            freq=freq,
        )
        
        # Reindex to include all timestamps
        df_filled = df.reindex(full_index)
        
        missing_count = df_filled.isna().any(axis=1).sum()
        
        if missing_count > 0:
            logger.info(f"Filling {missing_count} missing candles using '{method}' method")
            
            if method == 'forward':
                # Forward fill (use previous candle's close as next candle's open)
                df_filled = df_filled.fillna(method='ffill')
            elif method == 'interpolate':
                # Linear interpolation
                df_filled = df_filled.interpolate(method='linear')
            elif method == 'zero':
                # Fill with zeros (use sparingly)
                df_filled = df_filled.fillna(0)
            else:
                raise ValueError(f"Unknown fill method: {method}")
        
        return df_filled
    
    def detect_outliers(
        self,
        df: pd.DataFrame,
        column: str = 'close',
        method: str = 'iqr',
        threshold: float = 3.0,
    ) -> pd.Series:
        """Detect outliers in price data.
        
        Args:
            df: DataFrame with price data
            column: Column to check for outliers
            method: Detection method ('iqr', 'zscore', 'rolling')
            threshold: Threshold for outlier detection
            
        Returns:
            Boolean Series indicating outliers (True = outlier)
        """
        if column not in df.columns:
            raise ValueError(f"Column '{column}' not found in DataFrame")
        
        series = df[column]
        
        if method == 'iqr':
            # Interquartile range method
            Q1 = series.quantile(0.25)
            Q3 = series.quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - threshold * IQR
            upper_bound = Q3 + threshold * IQR
            outliers = (series < lower_bound) | (series > upper_bound)
            
        elif method == 'zscore':
            # Z-score method
            z_scores = (series - series.mean()) / series.std()
            outliers = np.abs(z_scores) > threshold
            
        elif method == 'rolling':
            # Rolling window method
            window = int(threshold)
            rolling_mean = series.rolling(window=window, center=True).mean()
            rolling_std = series.rolling(window=window, center=True).std()
            z_scores = np.abs((series - rolling_mean) / rolling_std)
            outliers = z_scores > 3  # Fixed 3-sigma threshold for rolling
            
        else:
            raise ValueError(f"Unknown outlier detection method: {method}")
        
        outlier_count = outliers.sum()
        if outlier_count > 0:
            logger.warning(
                f"Detected {outlier_count} outliers in '{column}' "
                f"using {method} method"
            )
        
        return outliers
    
    def remove_outliers(
        self,
        df: pd.DataFrame,
        column: str = 'close',
        method: str = 'iqr',
        threshold: float = 3.0,
        replace_method: str = 'interpolate',
    ) -> pd.DataFrame:
        """Remove or replace outliers in price data.
        
        Args:
            df: DataFrame with price data
            column: Column to process
            method: Detection method
            threshold: Threshold for outlier detection
            replace_method: How to replace outliers ('interpolate', 'forward', 'remove')
            
        Returns:
            DataFrame with outliers handled
        """
        outliers = self.detect_outliers(df, column, method, threshold)
        
        if not outliers.any():
            return df
        
        df_clean = df.copy()
        
        if replace_method == 'remove':
            # Remove rows with outliers
            df_clean = df_clean[~outliers]
            logger.info(f"Removed {outliers.sum()} outlier rows")
            
        elif replace_method == 'interpolate':
            # Replace outliers with interpolated values
            df_clean.loc[outliers, column] = np.nan
            df_clean[column] = df_clean[column].interpolate(method='linear')
            logger.info(f"Interpolated {outliers.sum()} outlier values")
            
        elif replace_method == 'forward':
            # Replace outliers with forward fill
            df_clean.loc[outliers, column] = np.nan
            df_clean[column] = df_clean[column].fillna(method='ffill')
            logger.info(f"Forward-filled {outliers.sum()} outlier values")
            
        else:
            raise ValueError(f"Unknown replace method: {replace_method}")
        
        return df_clean
    
    def calculate_returns(
        self,
        df: pd.DataFrame,
        column: str = 'close',
        periods: int = 1,
        log_returns: bool = True,
    ) -> pd.Series:
        """Calculate returns.
        
        Args:
            df: DataFrame with price data
            column: Column to calculate returns for
            periods: Number of periods for return calculation
            log_returns: If True, calculate log returns; else simple returns
            
        Returns:
            Series with returns
        """
        if column not in df.columns:
            raise ValueError(f"Column '{column}' not found")
        
        prices = df[column]
        
        if log_returns:
            # Log returns: ln(P_t / P_{t-1})
            returns = np.log(prices / prices.shift(periods))
        else:
            # Simple returns: (P_t - P_{t-1}) / P_{t-1}
            returns = prices.pct_change(periods=periods)
        
        return returns
    
    def normalize_timestamps(self, df: pd.DataFrame) -> pd.DataFrame:
        """Ensure timestamps are properly formatted and in UTC.
        
        Args:
            df: DataFrame with datetime index
            
        Returns:
            DataFrame with normalized timestamps
        """
        if not isinstance(df.index, pd.DatetimeIndex):
            logger.warning("Index is not DatetimeIndex, attempting conversion")
            df.index = pd.to_datetime(df.index)
        
        # Convert to UTC if not already
        if df.index.tz is None:
            logger.debug("Converting timestamps to UTC")
            df.index = df.index.tz_localize('UTC')
        elif df.index.tz != 'UTC':
            logger.debug(f"Converting timestamps from {df.index.tz} to UTC")
            df.index = df.index.tz_convert('UTC')
        
        # Sort by timestamp
        df = df.sort_index()
        
        return df
    
    def resample_timeframe(
        self,
        df: pd.DataFrame,
        target_timeframe: str,
    ) -> pd.DataFrame:
        """Resample data to different timeframe.
        
        Args:
            df: DataFrame with OHLCV data
            target_timeframe: Target timeframe (e.g., '5m', '1h', '1d')
            
        Returns:
            Resampled DataFrame
        """
        # Map timeframe to pandas frequency
        freq_map = {
            '1m': '1min',
            '5m': '5min',
            '15m': '15min',
            '30m': '30min',
            '1h': '1H',
            '4h': '4H',
            '1d': '1D',
            '1w': '1W',
        }
        
        if target_timeframe not in freq_map:
            raise ValueError(f"Unsupported timeframe: {target_timeframe}")
        
        freq = freq_map[target_timeframe]
        
        # Resample OHLCV data
        resampled = df.resample(freq).agg({
            'open': 'first',
            'high': 'max',
            'low': 'min',
            'close': 'last',
            'volume': 'sum',
        })
        
        # Remove rows with NaN (incomplete candles)
        resampled = resampled.dropna()
        
        logger.info(
            f"Resampled {len(df)} rows to {len(resampled)} rows "
            f"at {target_timeframe} timeframe"
        )
        
        return resampled
