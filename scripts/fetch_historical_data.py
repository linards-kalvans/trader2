#!/usr/bin/env python3
"""Fetch historical OHLCV data from Binance and store as Parquet.

This script downloads historical data for specified symbols and timeframes,
processes it, and stores it in Parquet format for efficient access.

Usage:
    python scripts/fetch_historical_data.py --symbols BTCUSDT ETHUSDT --timeframes 5m 1h
    python scripts/fetch_historical_data.py --top 10 --days 180
"""

import argparse
from datetime import datetime, timedelta
from pathlib import Path
import sys

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from trader2.data.binance_client import BinanceVisionClient
from trader2.data.storage import DataStorage
from trader2.data.preprocessor import DataPreprocessor
from trader2.utils.logging import get_logger

logger = get_logger("fetch_data")


# Top cryptocurrencies by market cap (EUR pairs)
TOP_SYMBOLS_EUR = [
    "BTCEUR",    # Bitcoin
    "ETHEUR",    # Ethereum
    "BNBEUR",    # Binance Coin
    "SOLEUR",    # Solana
    "XRPEUR",    # Ripple
    "ADAEUR",    # Cardano
    "DOGEEUR",   # Dogecoin
    "AVAXEUR",   # Avalanche
    "DOTEUR",    # Polkadot
    "MATICEUR",  # Polygon
    "LINKEUR",   # Chainlink
    "UNIEUR",    # Uniswap
    "ATOMEUR",   # Cosmos
    "LTCEUR",    # Litecoin
    "ETCEUR",    # Ethereum Classic
    "XLMEUR",    # Stellar
    "ALGOEUR",   # Algorand
    "FILEUR",    # Filecoin
    "VETEUR",    # VeChain
    "ICPEUR",    # Internet Computer
]

# Legacy USDT pairs (for backwards compatibility)
TOP_SYMBOLS_USDT = [
    "BTCUSDT", "ETHUSDT", "BNBUSDT", "SOLUSDT", "XRPUSDT",
    "ADAUSDT", "DOGEUSDT", "AVAXUSDT", "DOTUSDT", "MATICUSDT",
    "LINKUSDT", "UNIUSDT", "ATOMUSDT", "LTCUSDT", "ETCUSDT",
    "XLMUSDT", "ALGOUSDT", "FILUSDT", "VETUSDT", "ICPUSDT",
]

# Default to EUR
TOP_SYMBOLS = TOP_SYMBOLS_EUR


def fetch_and_store(
    symbols: list[str],
    timeframes: list[str],
    days: int,
    client: BinanceVisionClient,
    storage: DataStorage,
    preprocessor: DataPreprocessor,
) -> None:
    """Fetch and store data for symbols and timeframes.
    
    Args:
        symbols: List of trading symbols
        timeframes: List of timeframes
        days: Number of days of historical data
        client: Binance client
        storage: Data storage
        preprocessor: Data preprocessor
    """
    end_date = datetime.now().strftime("%Y-%m-%d")
    start_date = (datetime.now() - timedelta(days=days)).strftime("%Y-%m-%d")
    
    logger.info(
        f"Fetching {len(symbols)} symbols × {len(timeframes)} timeframes "
        f"for {days} days ({start_date} to {end_date})"
    )
    
    total = len(symbols) * len(timeframes)
    current = 0
    
    for symbol in symbols:
        for timeframe in timeframes:
            current += 1
            logger.info(f"[{current}/{total}] Processing {symbol} {timeframe}")
            
            try:
                # Download data
                df = client.download_klines(
                    symbol=symbol,
                    interval=timeframe,
                    start_date=start_date,
                    end_date=end_date,
                )
                
                if df.empty:
                    logger.warning(f"No data downloaded for {symbol} {timeframe}")
                    continue
                
                # Preprocess
                df = preprocessor.clean_ohlcv(df)
                df = preprocessor.normalize_timestamps(df)
                
                # Validate
                is_valid, errors = preprocessor.validate_ohlc(df)
                if not is_valid:
                    logger.warning(f"Validation errors for {symbol} {timeframe}: {errors}")
                
                # Store
                file_path = storage.save_ohlcv(
                    df=df,
                    symbol=symbol,
                    timeframe=timeframe,
                    exchange="binance",
                    metadata={
                        "source": "binance_vision",
                        "download_date": datetime.now().isoformat(),
                        "days_requested": days,
                    }
                )
                
                logger.info(f"✓ Saved {len(df)} rows to {file_path.name}")
                
            except Exception as e:
                logger.error(f"Failed to process {symbol} {timeframe}: {e}")
                continue


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Fetch historical crypto data from Binance"
    )
    
    parser.add_argument(
        "--symbols",
        nargs="+",
        help="Trading symbols (e.g., BTCUSDT ETHUSDT)",
    )
    
    parser.add_argument(
        "--top",
        type=int,
        help="Use top N symbols by market cap",
    )

    parser.add_argument(
        "--quote",
        choices=["EUR", "USDT", "USD"],
        default="EUR",
        help="Quote currency (default: EUR)",
    )
    
    parser.add_argument(
        "--timeframes",
        nargs="+",
        default=["5m", "1h"],
        help="Timeframes to download (default: 5m 1h)",
    )
    
    parser.add_argument(
        "--days",
        type=int,
        default=180,
        help="Number of days of historical data (default: 180)",
    )
    
    parser.add_argument(
        "--data-dir",
        default="data",
        help="Data directory (default: data)",
    )
    
    args = parser.parse_args()
    
    # Determine symbols
    if args.symbols:
        symbols = args.symbols
    elif args.top:
        # Select symbol list based on quote currency
        if args.quote == "USDT" or args.quote == "USD":
            symbol_list = TOP_SYMBOLS_USDT
        else:  # EUR
            symbol_list = TOP_SYMBOLS_EUR
        symbols = symbol_list[:args.top]
    else:
        # Default: top 5 EUR pairs
        symbol_list = TOP_SYMBOLS_EUR if args.quote == "EUR" else TOP_SYMBOLS_USDT
        symbols = symbol_list[:5]
        logger.info(f"No symbols specified, using default top 5 {args.quote} pairs")
    
    logger.info(f"Symbols: {', '.join(symbols)}")
    logger.info(f"Timeframes: {', '.join(args.timeframes)}")
    logger.info(f"Days: {args.days}")
    
    # Initialize components
    client = BinanceVisionClient(rate_limit_delay=0.5)
    storage = DataStorage(base_path=args.data_dir)
    preprocessor = DataPreprocessor(strict_validation=False)
    
    # Fetch and store
    fetch_and_store(
        symbols=symbols,
        timeframes=args.timeframes,
        days=args.days,
        client=client,
        storage=storage,
        preprocessor=preprocessor,
    )
    
    logger.info("✓ Data fetch completed!")
    
    # Print summary
    logger.info("\nData Summary:")
    for symbol in symbols:
        info = storage.get_data_info(symbol, args.timeframes[0])
        if info.get("available"):
            logger.info(
                f"  {symbol}: {info['num_files']} files, "
                f"{info['total_size_mb']:.1f} MB, "
                f"{info['start_date']} to {info['end_date']}"
            )


if __name__ == "__main__":
    main()
