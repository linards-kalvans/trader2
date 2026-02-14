"""Trader2 - Crypto Trading Bot with Kalman Filter and MESA.

A sophisticated crypto trading bot leveraging Kalman filters for dynamic
state estimation and MESA (Maximum Entropy Spectral Analysis) for cycle
detection to create adaptive trading strategies.
"""

__version__ = "0.1.0"
__author__ = "Trader2 Team"

# Import key utilities for convenient access
from trader2.utils.config import load_config, get_config, load_strategy_config
from trader2.utils.logging import get_logger, setup_logging

__all__ = [
    "__version__",
    "load_config",
    "get_config",
    "load_strategy_config",
    "get_logger",
    "setup_logging",
]
