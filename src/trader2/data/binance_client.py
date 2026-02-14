"""Binance data client for historical OHLCV data.

This module provides access to Binance historical data via the Binance Vision API
(data-api.binance.vision) which offers free, anonymous access to historical klines.
"""

from datetime import datetime, timedelta
from typing import List, Optional, Tuple
import time
from pathlib import Path

import pandas as pd
import requests
from loguru import logger


class BinanceVisionClient:
    """Client for downloading historical data from Binance Vision API.
    
    The Binance Vision API provides free access to historical market data
    without requiring authentication. Data is available from 2017 onwards.
    
    Base URL: https://data-api.binance.vision
    """
    
    BASE_URL = "https://data-api.binance.vision"
    
    # Supported timeframes (intervals)
    TIMEFRAMES = {
        "1m": "1m",
        "3m": "3m",
        "5m": "5m",
        "15m": "15m",
        "30m": "30m",
        "1h": "1h",
        "2h": "2h",
        "4h": "4h",
        "6h": "6h",
        "8h": "8h",
        "12h": "12h",
        "1d": "1d",
        "3d": "3d",
        "1w": "1w",
        "1M": "1M",
    }
    
    def __init__(self, rate_limit_delay: float = 0.5):
        """Initialize Binance Vision client.
        
        Args:
            rate_limit_delay: Delay between requests in seconds (default: 0.5s)
        """
        self.rate_limit_delay = rate_limit_delay
        self.session = requests.Session()
        self.session.headers.update({"User-Agent": "trader2/0.1.0"})
    
    def download_klines(
        self,
        symbol: str,
        interval: str,
        start_date: str,
        end_date: Optional[str] = None,
        limit: int = 1000,
    ) -> pd.DataFrame:
        """Download historical kline (candlestick) data.
        
        Args:
            symbol: Trading pair symbol (e.g., 'BTCUSDT')
            interval: Timeframe (e.g., '1m', '5m', '1h', '1d')
            start_date: Start date as string 'YYYY-MM-DD'
            end_date: End date as string 'YYYY-MM-DD' (default: today)
            limit: Maximum number of candles per request (default: 1000, max: 1000)
            
        Returns:
            DataFrame with OHLCV data
            
        Raises:
            ValueError: If invalid parameters
            requests.RequestException: If API request fails
        """
        # Validate inputs
        if interval not in self.TIMEFRAMES:
            raise ValueError(
                f"Invalid interval '{interval}'. "
                f"Supported: {', '.join(self.TIMEFRAMES.keys())}"
            )
        
        if limit > 1000:
            logger.warning(f"Limit {limit} exceeds maximum 1000, using 1000")
            limit = 1000
        
        # Parse dates
        start_dt = datetime.strptime(start_date, "%Y-%m-%d")
        end_dt = datetime.strptime(end_date, "%Y-%m-%d") if end_date else datetime.now()
        
        # Build API endpoint
        # Note: Binance API uses millisecond timestamps
        start_ms = int(start_dt.timestamp() * 1000)
        end_ms = int(end_dt.timestamp() * 1000)
        
        all_data = []
        current_start = start_ms
        
        logger.info(
            f"Downloading {symbol} {interval} data from {start_date} to "
            f"{end_date or 'now'}"
        )
        
        while current_start < end_ms:
            # Build request URL
            url = f"{self.BASE_URL}/api/v3/klines"
            params = {
                "symbol": symbol,
                "interval": interval,
                "startTime": current_start,
                "endTime": end_ms,
                "limit": limit,
            }
            
            try:
                response = self.session.get(url, params=params, timeout=30)
                response.raise_for_status()
                
                klines = response.json()
                
                if not klines:
                    logger.info("No more data available")
                    break
                
                all_data.extend(klines)
                
                # Update start time for next request (use last kline's close time + 1)
                last_close_time = klines[-1][6]  # Close time is at index 6
                current_start = last_close_time + 1
                
                logger.debug(
                    f"Downloaded {len(klines)} candles, "
                    f"total: {len(all_data)}, "
                    f"last time: {datetime.fromtimestamp(last_close_time/1000)}"
                )
                
                # Rate limiting
                time.sleep(self.rate_limit_delay)
                
            except requests.RequestException as e:
                logger.error(f"Failed to download data: {e}")
                raise
        
        # Convert to DataFrame
        df = self._klines_to_dataframe(all_data)
        
        logger.info(
            f"Downloaded {len(df)} candles for {symbol} {interval} "
            f"({df.index[0]} to {df.index[-1]})"
        )
        
        return df
    
    def _klines_to_dataframe(self, klines: List[List]) -> pd.DataFrame:
        """Convert raw klines data to pandas DataFrame.
        
        Args:
            klines: List of kline data from Binance API
            
        Returns:
            DataFrame with OHLCV data
        """
        if not klines:
            return pd.DataFrame()
        
        # Kline structure from Binance:
        # [
        #   Open time,
        #   Open,
        #   High,
        #   Low,
        #   Close,
        #   Volume,
        #   Close time,
        #   Quote asset volume,
        #   Number of trades,
        #   Taker buy base asset volume,
        #   Taker buy quote asset volume,
        #   Ignore
        # ]
        
        df = pd.DataFrame(klines, columns=[
            "timestamp",
            "open",
            "high",
            "low",
            "close",
            "volume",
            "close_time",
            "quote_volume",
            "trades",
            "taker_buy_base",
            "taker_buy_quote",
            "ignore",
        ])
        
        # Convert types
        df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
        df["close_time"] = pd.to_datetime(df["close_time"], unit="ms", utc=True)
        
        # Convert numeric columns
        numeric_cols = ["open", "high", "low", "close", "volume", 
                       "quote_volume", "taker_buy_base", "taker_buy_quote"]
        df[numeric_cols] = df[numeric_cols].astype(float)
        df["trades"] = df["trades"].astype(int)
        
        # Set timestamp as index
        df.set_index("timestamp", inplace=True)
        
        # Drop unnecessary columns
        df.drop(columns=["ignore", "close_time"], inplace=True)
        
        return df
    
    def list_symbols(self, quote_asset: str = "EUR") -> List[str]:
        """List available trading symbols.

        Args:
            quote_asset: Quote asset to filter by (default: 'EUR')

        Returns:
            List of symbol names
        """
        url = f"{self.BASE_URL}/api/v3/exchangeInfo"
        
        try:
            response = self.session.get(url, timeout=30)
            response.raise_for_status()
            
            data = response.json()
            symbols = [
                s["symbol"] 
                for s in data["symbols"] 
                if s["symbol"].endswith(quote_asset) and s["status"] == "TRADING"
            ]
            
            logger.info(f"Found {len(symbols)} {quote_asset} trading pairs")
            return symbols
            
        except requests.RequestException as e:
            logger.error(f"Failed to list symbols: {e}")
            raise
    
    def get_earliest_data_timestamp(self, symbol: str, interval: str) -> datetime:
        """Get the earliest available data timestamp for a symbol.
        
        Args:
            symbol: Trading pair symbol
            interval: Timeframe
            
        Returns:
            Earliest available timestamp
        """
        url = f"{self.BASE_URL}/api/v3/klines"
        params = {
            "symbol": symbol,
            "interval": interval,
            "limit": 1,
            "startTime": 0,  # Request from beginning
        }
        
        try:
            response = self.session.get(url, params=params, timeout=30)
            response.raise_for_status()
            
            klines = response.json()
            if klines:
                timestamp_ms = klines[0][0]
                dt = datetime.fromtimestamp(timestamp_ms / 1000, tz=None)
                logger.info(f"Earliest data for {symbol} {interval}: {dt}")
                return dt
            else:
                raise ValueError(f"No data available for {symbol} {interval}")
                
        except requests.RequestException as e:
            logger.error(f"Failed to get earliest timestamp: {e}")
            raise
