"""Logging configuration for trader2.

This module sets up structured logging using loguru with configurable
formats (JSON/text), rotation, and retention policies.
"""

import sys
from pathlib import Path
from typing import Optional
from loguru import logger
import json


def setup_logging(
    level: str = "INFO",
    log_format: str = "json",
    log_path: str = "logs/",
    rotation: str = "daily",
    retention_days: int = 30,
    console_output: bool = True,
) -> None:
    """Configure logging with loguru.
    
    Args:
        level: Logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL)
        log_format: Format type ("json" or "text")
        log_path: Directory for log files
        rotation: Log rotation policy ("daily", "weekly", "1 MB", etc.)
        retention_days: Number of days to retain logs
        console_output: Whether to output to console
    """
    # Remove default handler
    logger.remove()
    
    # Create logs directory if it doesn't exist
    log_dir = Path(log_path)
    log_dir.mkdir(parents=True, exist_ok=True)
    
    # Define formats
    if log_format == "json":
        # JSON format for structured logging
        # Note: Using a simple text format for file logging since loguru's format system
        # doesn't work well with custom formatters returning JSON strings
        file_format = (
            "{{\"timestamp\":\"{time:YYYY-MM-DD HH:mm:ss}\","
            "\"level\":\"{level}\","
            "\"logger\":\"{name}\","
            "\"function\":\"{function}\","
            "\"line\":{line},"
            "\"message\":\"{message}\"}}"
        )
        console_format = (
            "<green>{time:YYYY-MM-DD HH:mm:ss}</green> | "
            "<level>{level: <8}</level> | "
            "<cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - "
            "<level>{message}</level>"
        )
    else:
        # Text format (human-readable)
        file_format = (
            "{time:YYYY-MM-DD HH:mm:ss} | "
            "{level: <8} | "
            "{name}:{function}:{line} - "
            "{message}"
        )
        console_format = file_format
    
    # Add console handler
    if console_output:
        logger.add(
            sys.stdout,
            format=console_format,
            level=level,
            colorize=True,
            backtrace=True,
            diagnose=True,
        )
    
    # Add file handler
    log_file = log_dir / "trader2_{time:YYYY-MM-DD}.log"
    logger.add(
        log_file,
        format=file_format,
        level=level,
        rotation=rotation,
        retention=f"{retention_days} days",
        compression="zip",
        backtrace=True,
        diagnose=True,
    )
    
    # Add error file handler (only errors and critical)
    error_log_file = log_dir / "trader2_error_{time:YYYY-MM-DD}.log"
    logger.add(
        error_log_file,
        format=file_format,
        level="ERROR",
        rotation=rotation,
        retention=f"{retention_days} days",
        compression="zip",
        backtrace=True,
        diagnose=True,
    )
    
    logger.info(f"Logging initialized at level {level}")


def get_logger(name: Optional[str] = None):
    """Get logger instance.
    
    Args:
        name: Optional logger name for context
        
    Returns:
        Logger instance
    """
    if name:
        return logger.bind(logger_name=name)
    return logger


# Initialize with default settings (can be overridden by calling setup_logging)
setup_logging()


# Example usage and helper functions
def log_trade(
    symbol: str,
    action: str,
    price: float,
    quantity: float,
    metadata: Optional[dict] = None
) -> None:
    """Log a trade execution.
    
    Args:
        symbol: Trading symbol
        action: Trade action (BUY, SELL, etc.)
        price: Execution price
        quantity: Trade quantity
        metadata: Additional trade information
    """
    logger.info(
        f"Trade executed: {action} {quantity} {symbol} @ {price}",
        extra={
            "trade": {
                "symbol": symbol,
                "action": action,
                "price": price,
                "quantity": quantity,
                "metadata": metadata or {},
            }
        }
    )


def log_signal(
    strategy: str,
    symbol: str,
    signal_type: str,
    confidence: float,
    metadata: Optional[dict] = None
) -> None:
    """Log a trading signal generation.
    
    Args:
        strategy: Strategy name
        symbol: Trading symbol
        signal_type: Signal type (BUY, SELL, HOLD, etc.)
        confidence: Signal confidence (0-1)
        metadata: Additional signal information
    """
    logger.info(
        f"Signal generated: {strategy} -> {signal_type} for {symbol} (confidence: {confidence:.2f})",
        extra={
            "signal": {
                "strategy": strategy,
                "symbol": symbol,
                "type": signal_type,
                "confidence": confidence,
                "metadata": metadata or {},
            }
        }
    )


def log_backtest_result(
    strategy: str,
    performance: dict,
    metadata: Optional[dict] = None
) -> None:
    """Log backtest results.
    
    Args:
        strategy: Strategy name
        performance: Performance metrics dictionary
        metadata: Additional backtest information
    """
    logger.info(
        f"Backtest completed for {strategy}",
        extra={
            "backtest": {
                "strategy": strategy,
                "performance": performance,
                "metadata": metadata or {},
            }
        }
    )
