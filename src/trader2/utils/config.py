"""Configuration management for trader2.

This module provides utilities for loading and validating configuration files.
Supports YAML format with Pydantic validation.
"""

from pathlib import Path
from typing import Any, Dict, Optional
import yaml
from pydantic import BaseModel, Field, field_validator
from pydantic_settings import BaseSettings


class ProjectConfig(BaseModel):
    """Project configuration model."""
    
    name: str
    version: str
    environment: str = Field(default="development", pattern="^(development|staging|production)$")


class DataStorageConfig(BaseModel):
    """Data storage configuration."""
    
    backend: str = Field(default="parquet", pattern="^(parquet|hdf5)$")
    path: str = "data/"
    compression: str = "snappy"


class DataCacheConfig(BaseModel):
    """Data cache configuration."""
    
    enabled: bool = True
    max_size_mb: int = Field(default=1024, gt=0)
    ttl_seconds: int = Field(default=3600, gt=0)


class DataConfig(BaseModel):
    """Data configuration."""
    
    source: str = "binance"
    storage: DataStorageConfig = Field(default_factory=DataStorageConfig)
    cache: DataCacheConfig = Field(default_factory=DataCacheConfig)


class LoggingConfig(BaseModel):
    """Logging configuration."""
    
    level: str = Field(default="INFO", pattern="^(DEBUG|INFO|WARNING|ERROR|CRITICAL)$")
    format: str = Field(default="json", pattern="^(json|text)$")
    path: str = "logs/"
    rotation: str = "daily"
    retention_days: int = Field(default=30, gt=0)
    console_output: bool = True


class BacktestingConfig(BaseModel):
    """Backtesting configuration."""
    
    initial_capital: float = Field(default=10000.0, gt=0)
    commission: float = Field(default=0.001, ge=0, le=1)
    slippage: float = Field(default=0.0005, ge=0, le=1)


class RiskConfig(BaseModel):
    """Risk management configuration."""
    
    max_position_size: float = Field(default=0.1, gt=0, le=1)
    max_leverage: float = Field(default=1.0, ge=1, le=10)
    max_drawdown: float = Field(default=0.2, gt=0, le=1)
    daily_loss_limit: float = Field(default=0.05, gt=0, le=1)


class ExchangeConfig(BaseModel):
    """Exchange configuration."""
    
    testnet: bool = False
    rate_limit: bool = True
    enable_rate_limit: bool = True
    timeout: int = Field(default=30000, gt=0)


class Config(BaseModel):
    """Main configuration model."""
    
    project: ProjectConfig
    data: DataConfig = Field(default_factory=DataConfig)
    logging: LoggingConfig = Field(default_factory=LoggingConfig)
    backtesting: BacktestingConfig = Field(default_factory=BacktestingConfig)
    risk: RiskConfig = Field(default_factory=RiskConfig)
    exchange: Dict[str, ExchangeConfig] = Field(default_factory=dict)


class ConfigLoader:
    """Load and manage configuration files."""
    
    def __init__(self, config_dir: str = "config"):
        """Initialize config loader.
        
        Args:
            config_dir: Directory containing configuration files
        """
        self.config_dir = Path(config_dir)
        self._config: Optional[Config] = None
    
    def load(self, config_name: str = "default") -> Config:
        """Load configuration from file.
        
        Args:
            config_name: Name of config file (without .yaml extension)
            
        Returns:
            Validated Config object
            
        Raises:
            FileNotFoundError: If config file doesn't exist
            ValueError: If config is invalid
        """
        config_path = self.config_dir / f"{config_name}.yaml"
        
        if not config_path.exists():
            raise FileNotFoundError(f"Config file not found: {config_path}")
        
        with open(config_path, 'r') as f:
            config_dict = yaml.safe_load(f)
        
        self._config = Config(**config_dict)
        return self._config
    
    def load_strategy_config(self, strategy_name: str) -> Dict[str, Any]:
        """Load strategy-specific configuration.
        
        Args:
            strategy_name: Name of strategy config file
            
        Returns:
            Strategy configuration dictionary
            
        Raises:
            FileNotFoundError: If strategy config doesn't exist
        """
        strategy_path = self.config_dir / "strategies" / f"{strategy_name}.yaml"
        
        if not strategy_path.exists():
            raise FileNotFoundError(f"Strategy config not found: {strategy_path}")
        
        with open(strategy_path, 'r') as f:
            return yaml.safe_load(f)
    
    @property
    def config(self) -> Config:
        """Get current configuration.
        
        Returns:
            Config object
            
        Raises:
            RuntimeError: If config hasn't been loaded yet
        """
        if self._config is None:
            raise RuntimeError("Config not loaded. Call load() first.")
        return self._config


# Global config loader instance
_config_loader = ConfigLoader()


def load_config(config_name: str = "default") -> Config:
    """Load configuration (convenience function).
    
    Args:
        config_name: Name of config file
        
    Returns:
        Validated Config object
    """
    return _config_loader.load(config_name)


def get_config() -> Config:
    """Get current configuration.
    
    Returns:
        Config object
        
    Raises:
        RuntimeError: If config hasn't been loaded
    """
    return _config_loader.config


def load_strategy_config(strategy_name: str) -> Dict[str, Any]:
    """Load strategy configuration (convenience function).
    
    Args:
        strategy_name: Name of strategy
        
    Returns:
        Strategy configuration dictionary
    """
    return _config_loader.load_strategy_config(strategy_name)
