"""Data storage module with Parquet and DuckDB support.

This module provides efficient storage and querying of time-series data
using Parquet format for storage and DuckDB for fast SQL queries.
"""

from datetime import datetime
from pathlib import Path
from typing import Optional, Dict, Any, List
import json

import pandas as pd
import duckdb
from loguru import logger


class DataStorage:
    """Manage storage and retrieval of trading data.
    
    Features:
    - Parquet format for efficient columnar storage
    - DuckDB for fast SQL queries directly on Parquet files
    - Partitioning by symbol/date for efficient queries
    - Metadata tracking
    """
    
    def __init__(
        self,
        base_path: str = "data",
        compression: str = "snappy",
    ):
        """Initialize data storage.
        
        Args:
            base_path: Base directory for data storage
            compression: Compression algorithm for Parquet (snappy, gzip, zstd)
        """
        self.base_path = Path(base_path)
        self.compression = compression
        
        # Create directories
        self.raw_path = self.base_path / "raw"
        self.processed_path = self.base_path / "processed"
        self.cache_path = self.base_path / "cache"
        
        for path in [self.raw_path, self.processed_path, self.cache_path]:
            path.mkdir(parents=True, exist_ok=True)
        
        # Initialize DuckDB connection (in-memory)
        self.conn = duckdb.connect()
        
        logger.info(f"DataStorage initialized at {self.base_path}")
    
    def save_ohlcv(
        self,
        df: pd.DataFrame,
        symbol: str,
        timeframe: str,
        exchange: str = "binance",
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Path:
        """Save OHLCV data to Parquet format.
        
        Data is partitioned by exchange/symbol/timeframe/year/month for
        efficient querying.
        
        Args:
            df: DataFrame with OHLCV data (timestamp index)
            symbol: Trading symbol (e.g., 'BTCUSDT')
            timeframe: Timeframe (e.g., '5m', '1h')
            exchange: Exchange name (default: 'binance')
            metadata: Optional metadata to save alongside data
            
        Returns:
            Path to saved file
        """
        if df.empty:
            logger.warning("Empty DataFrame, skipping save")
            return None
        
        # Ensure timestamp index
        if not isinstance(df.index, pd.DatetimeIndex):
            raise ValueError("DataFrame must have DatetimeIndex")
        
        # Normalize symbol for filename (remove '/')
        symbol_normalized = symbol.replace("/", "")
        
        # Get year/month from first timestamp for partitioning
        first_date = df.index[0]
        year = first_date.year
        month = first_date.month
        
        # Build path: data/raw/binance/BTCUSDT/5m/2024/01/
        partition_path = (
            self.raw_path / exchange / symbol_normalized / 
            timeframe / str(year) / f"{month:02d}"
        )
        partition_path.mkdir(parents=True, exist_ok=True)
        
        # File name includes date range
        last_date = df.index[-1]
        filename = (
            f"{symbol_normalized}_{timeframe}_"
            f"{first_date.strftime('%Y%m%d')}_to_{last_date.strftime('%Y%m%d')}.parquet"
        )
        file_path = partition_path / filename
        
        # Save to Parquet
        df.to_parquet(
            file_path,
            compression=self.compression,
            index=True,
        )
        
        logger.info(
            f"Saved {len(df)} rows to {file_path} "
            f"({file_path.stat().st_size / 1024:.1f} KB)"
        )
        
        # Save metadata if provided
        if metadata:
            metadata_path = file_path.with_suffix(".json")
            metadata_full = {
                "symbol": symbol,
                "timeframe": timeframe,
                "exchange": exchange,
                "rows": len(df),
                "start_date": df.index[0].isoformat(),
                "end_date": df.index[-1].isoformat(),
                "columns": list(df.columns),
                "saved_at": datetime.now().isoformat(),
                **metadata,
            }
            with open(metadata_path, 'w') as f:
                json.dump(metadata_full, f, indent=2)
        
        return file_path
    
    def load_ohlcv(
        self,
        symbol: str,
        timeframe: str,
        start_date: Optional[datetime] = None,
        end_date: Optional[datetime] = None,
        exchange: str = "binance",
    ) -> pd.DataFrame:
        """Load OHLCV data from Parquet files.
        
        Args:
            symbol: Trading symbol
            timeframe: Timeframe
            start_date: Start date filter (optional)
            end_date: End date filter (optional)
            exchange: Exchange name
            
        Returns:
            DataFrame with OHLCV data
        """
        symbol_normalized = symbol.replace("/", "")
        
        # Build pattern for all files matching this symbol/timeframe
        pattern = (
            self.raw_path / exchange / symbol_normalized / 
            timeframe / "**" / "*.parquet"
        )
        
        # Find all matching files
        files = list(Path(self.raw_path).glob(
            f"{exchange}/{symbol_normalized}/{timeframe}/**/*.parquet"
        ))
        
        if not files:
            logger.warning(
                f"No data found for {symbol} {timeframe} at {exchange}"
            )
            return pd.DataFrame()
        
        logger.debug(f"Found {len(files)} Parquet files for {symbol} {timeframe}")
        
        # Read all files and concatenate
        dfs = []
        for file_path in files:
            df = pd.read_parquet(file_path)
            dfs.append(df)
        
        # Concatenate and sort
        df = pd.concat(dfs, axis=0)
        df = df.sort_index()
        
        # Remove duplicates (if any)
        df = df[~df.index.duplicated(keep='first')]
        
        # Filter by date range if provided
        if start_date:
            df = df[df.index >= start_date]
        if end_date:
            df = df[df.index <= end_date]
        
        logger.info(
            f"Loaded {len(df)} rows for {symbol} {timeframe} "
            f"({df.index[0]} to {df.index[-1]})"
        )
        
        return df
    
    def query_parquet(self, query: str) -> pd.DataFrame:
        """Execute SQL query directly on Parquet files using DuckDB.
        
        This allows efficient querying without loading entire datasets into memory.
        
        Example queries:
            # Count rows by symbol
            SELECT symbol, COUNT(*) FROM 'data/raw/binance/**/*.parquet' GROUP BY symbol
            
            # Get recent data
            SELECT * FROM 'data/raw/binance/BTCUSDT/5m/**/*.parquet' 
            WHERE timestamp > '2024-01-01' 
            ORDER BY timestamp DESC 
            LIMIT 1000
            
        Args:
            query: SQL query string
            
        Returns:
            DataFrame with query results
        """
        try:
            result = self.conn.execute(query).df()
            logger.debug(f"Query returned {len(result)} rows")
            return result
        except Exception as e:
            logger.error(f"Query failed: {e}")
            logger.error(f"Query: {query}")
            raise
    
    def get_available_symbols(self, exchange: str = "binance") -> List[str]:
        """Get list of symbols with available data.
        
        Args:
            exchange: Exchange name
            
        Returns:
            List of symbol names
        """
        exchange_path = self.raw_path / exchange
        
        if not exchange_path.exists():
            return []
        
        # Get all symbol directories
        symbols = [
            d.name for d in exchange_path.iterdir() 
            if d.is_dir()
        ]
        
        logger.info(f"Found {len(symbols)} symbols with data for {exchange}")
        return sorted(symbols)
    
    def get_data_info(self, symbol: str, timeframe: str, exchange: str = "binance") -> Dict[str, Any]:
        """Get information about available data for a symbol.
        
        Args:
            symbol: Trading symbol
            timeframe: Timeframe
            exchange: Exchange name
            
        Returns:
            Dictionary with data information
        """
        symbol_normalized = symbol.replace("/", "")
        
        # Find all files
        pattern = f"{exchange}/{symbol_normalized}/{timeframe}/**/*.parquet"
        files = list(self.raw_path.glob(pattern))
        
        if not files:
            return {
                "symbol": symbol,
                "timeframe": timeframe,
                "exchange": exchange,
                "available": False,
            }
        
        # Load first and last file to get date range
        first_file = min(files, key=lambda p: p.stem)
        last_file = max(files, key=lambda p: p.stem)
        
        first_df = pd.read_parquet(first_file)
        last_df = pd.read_parquet(last_file)
        
        total_size = sum(f.stat().st_size for f in files)
        
        return {
            "symbol": symbol,
            "timeframe": timeframe,
            "exchange": exchange,
            "available": True,
            "num_files": len(files),
            "total_size_mb": total_size / (1024 * 1024),
            "start_date": first_df.index[0].isoformat(),
            "end_date": last_df.index[-1].isoformat(),
            "files": [str(f) for f in files],
        }
    
    def save_processed(
        self,
        df: pd.DataFrame,
        name: str,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Path:
        """Save processed/feature-engineered data.
        
        Args:
            df: DataFrame to save
            name: Name for the dataset (used as filename)
            metadata: Optional metadata
            
        Returns:
            Path to saved file
        """
        file_path = self.processed_path / f"{name}.parquet"
        
        df.to_parquet(
            file_path,
            compression=self.compression,
            index=True,
        )
        
        logger.info(f"Saved processed data to {file_path}")
        
        # Save metadata
        if metadata:
            metadata_path = file_path.with_suffix(".json")
            metadata_full = {
                "name": name,
                "rows": len(df),
                "columns": list(df.columns),
                "saved_at": datetime.now().isoformat(),
                **metadata,
            }
            with open(metadata_path, 'w') as f:
                json.dump(metadata_full, f, indent=2)
        
        return file_path
    
    def load_processed(self, name: str) -> pd.DataFrame:
        """Load processed data.
        
        Args:
            name: Name of the dataset
            
        Returns:
            DataFrame
        """
        file_path = self.processed_path / f"{name}.parquet"
        
        if not file_path.exists():
            raise FileNotFoundError(f"Processed data not found: {file_path}")
        
        df = pd.read_parquet(file_path)
        logger.info(f"Loaded processed data from {file_path} ({len(df)} rows)")
        
        return df
    
    def close(self):
        """Close DuckDB connection."""
        if self.conn:
            self.conn.close()
            logger.debug("DuckDB connection closed")
