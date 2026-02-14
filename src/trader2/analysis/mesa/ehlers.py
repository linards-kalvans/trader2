"""Ehlers MESA indicators for cycle detection and adaptive filtering.

Based on John Ehlers' work on MESA (Maximum Entropy Spectral Analysis)
and Hilbert Transform for market cycle detection.

References:
- Ehlers, J. F. (2013). "Cycle Analytics for Traders"
- Ehlers, J. F. (2001). "Rocket Science for Traders"
"""

import numpy as np
import pandas as pd
from typing import Tuple, Optional
from numba import jit


@jit(nopython=True)
def _hilbert_transform_core(
    prices: np.ndarray,
    smooth_period: int = 6
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Core Hilbert Transform calculation (JIT compiled).
    
    Args:
        prices: Price series
        smooth_period: Period for smoothing
        
    Returns:
        Tuple of (in_phase, quadrature, phase)
    """
    n = len(prices)
    
    # Smooth prices
    smooth = np.zeros(n)
    for i in range(n):
        if i < smooth_period:
            smooth[i] = prices[i]
        else:
            smooth[i] = (prices[i] + prices[i-1] * 2 + prices[i-2] * 2 + 
                        prices[i-3] + prices[i-4]) / 7.0
    
    # Detrender (High Pass Filter)
    detrender = np.zeros(n)
    alpha = 0.0962  # 2 / (smooth_period + 1)
    for i in range(n):
        if i < 7:
            detrender[i] = 0
        else:
            detrender[i] = (
                (0.0962 * smooth[i] + 0.5769 * smooth[i-2] - 
                 0.5769 * smooth[i-4] - 0.0962 * smooth[i-6]) * 
                (0.075 * (i / 10.0) + 0.54)
            )
    
    # I and Q (In-Phase and Quadrature) components
    in_phase = np.zeros(n)
    quadrature = np.zeros(n)
    
    for i in range(n):
        if i < 7:
            in_phase[i] = 0
            quadrature[i] = 0
        else:
            # In-Phase: 3-bar SMA of detrender
            in_phase[i] = (detrender[i] + detrender[i-1] + detrender[i-2]) / 3.0
            
            # Quadrature: Hilbert Transform (90-degree phase shift)
            quadrature[i] = (
                0.0962 * detrender[i] + 0.5769 * detrender[i-2] - 
                0.5769 * detrender[i-4] - 0.0962 * detrender[i-6]
            )
    
    # Smooth I and Q
    smooth_in_phase = np.zeros(n)
    smooth_quadrature = np.zeros(n)
    
    for i in range(n):
        if i < 7:
            smooth_in_phase[i] = in_phase[i]
            smooth_quadrature[i] = quadrature[i]
        else:
            smooth_in_phase[i] = 0.33 * in_phase[i] + 0.67 * smooth_in_phase[i-1]
            smooth_quadrature[i] = 0.33 * quadrature[i] + 0.67 * smooth_quadrature[i-1]
    
    # Phase
    phase = np.zeros(n)
    for i in range(n):
        if smooth_in_phase[i] != 0:
            phase[i] = np.arctan(smooth_quadrature[i] / smooth_in_phase[i])
        else:
            phase[i] = 0
    
    return smooth_in_phase, smooth_quadrature, phase


@jit(nopython=True)
def _dominant_cycle_core(
    prices: np.ndarray,
    min_period: int = 8,
    max_period: int = 100
) -> np.ndarray:
    """Core dominant cycle calculation (JIT compiled).
    
    Args:
        prices: Price series
        min_period: Minimum cycle period
        max_period: Maximum cycle period
        
    Returns:
        Array of dominant cycle periods
    """
    n = len(prices)
    cycle_period = np.zeros(n)
    
    # Smooth prices
    smooth = np.zeros(n)
    for i in range(n):
        if i < 7:
            smooth[i] = prices[i]
        else:
            smooth[i] = (prices[i] + prices[i-1] * 2 + prices[i-2] * 2 + 
                        prices[i-3] + prices[i-4]) / 7.0
    
    # Calculate cycle using autocorrelation
    for i in range(n):
        if i < max_period:
            cycle_period[i] = min_period
            continue
        
        max_power = 0.0
        dominant_period = min_period
        
        # Find period with maximum correlation
        for period in range(min_period, max_period):
            if i < period:
                continue
            
            # Calculate autocorrelation at this lag
            correlation = 0.0
            for j in range(period):
                if i - j < 0 or i - period - j < 0:
                    continue
                correlation += smooth[i - j] * smooth[i - period - j]
            
            # Track maximum
            if correlation > max_power:
                max_power = correlation
                dominant_period = period
        
        # Smooth the cycle period
        if i > 0:
            cycle_period[i] = 0.25 * dominant_period + 0.75 * cycle_period[i-1]
        else:
            cycle_period[i] = dominant_period
    
    return cycle_period


def hilbert_transform(
    prices: np.ndarray,
    smooth_period: int = 6
) -> pd.DataFrame:
    """Calculate Hilbert Transform components.
    
    The Hilbert Transform decomposes a signal into in-phase and quadrature
    components, which represent the signal and its 90-degree phase-shifted
    version.
    
    Args:
        prices: Price series
        smooth_period: Period for initial smoothing
        
    Returns:
        DataFrame with columns: in_phase, quadrature, phase
    """
    in_phase, quadrature, phase = _hilbert_transform_core(prices, smooth_period)
    
    return pd.DataFrame({
        'in_phase': in_phase,
        'quadrature': quadrature,
        'phase': phase,
    })


def dominant_cycle_period(
    prices: np.ndarray,
    min_period: int = 8,
    max_period: int = 100
) -> np.ndarray:
    """Detect dominant cycle period using MESA.
    
    Uses Maximum Entropy Spectral Analysis to identify the dominant
    cycle period in the price series. This is the key innovation of
    MESA - it can detect cycles in data samples as short as one cycle period.
    
    Args:
        prices: Price series
        min_period: Minimum cycle period to detect (default: 8)
        max_period: Maximum cycle period to detect (default: 100)
        
    Returns:
        Array of dominant cycle periods for each bar
    """
    return _dominant_cycle_core(prices, min_period, max_period)


def mesa_sine_wave(
    prices: np.ndarray,
    smooth_period: int = 6
) -> pd.DataFrame:
    """Generate MESA sine wave and lead sine indicators.
    
    The MESA sine wave is constructed from the Hilbert Transform
    components and represents the idealized cycle at the dominant frequency.
    
    Args:
        prices: Price series
        smooth_period: Period for smoothing
        
    Returns:
        DataFrame with columns: sine, lead_sine, dc_phase
    """
    in_phase, quadrature, _ = _hilbert_transform_core(prices, smooth_period)
    
    n = len(prices)
    sine = np.zeros(n)
    lead_sine = np.zeros(n)
    dc_phase = np.zeros(n)
    
    for i in range(n):
        if i < 7:
            sine[i] = 0
            lead_sine[i] = 0
            dc_phase[i] = 0
            continue
        
        # DC Phase (instantaneous phase)
        if in_phase[i] != 0:
            dc_phase[i] = np.arctan(quadrature[i] / in_phase[i])
        
        # Sine wave
        sine[i] = np.sin(dc_phase[i])
        
        # Lead sine (45-degree lead)
        lead_sine[i] = np.sin(dc_phase[i] + np.pi / 4)
    
    # Smooth sine waves
    smooth_sine = np.zeros(n)
    smooth_lead_sine = np.zeros(n)
    
    for i in range(n):
        if i < 7:
            smooth_sine[i] = sine[i]
            smooth_lead_sine[i] = lead_sine[i]
        else:
            smooth_sine[i] = 0.33 * sine[i] + 0.67 * smooth_sine[i-1]
            smooth_lead_sine[i] = 0.33 * lead_sine[i] + 0.67 * smooth_lead_sine[i-1]
    
    return pd.DataFrame({
        'sine': smooth_sine,
        'lead_sine': smooth_lead_sine,
        'dc_phase': dc_phase,
    })


def mesa_adaptive_ma(
    prices: np.ndarray,
    min_period: int = 8,
    max_period: int = 100,
    fast_limit: float = 0.5,
    slow_limit: float = 0.05
) -> pd.DataFrame:
    """Calculate MESA Adaptive Moving Average (MAMA).
    
    The MAMA adapts its smoothing period based on the detected cycle period,
    making it more responsive during short cycles and smoother during long cycles.
    
    Args:
        prices: Price series
        min_period: Minimum cycle period
        max_period: Maximum cycle period
        fast_limit: Maximum alpha (fast response)
        slow_limit: Minimum alpha (slow response)
        
    Returns:
        DataFrame with columns: mama, fama (following adaptive MA), cycle_period
    """
    cycle_periods = dominant_cycle_period(prices, min_period, max_period)
    
    n = len(prices)
    mama = np.zeros(n)
    fama = np.zeros(n)
    
    # Initialize
    mama[0] = prices[0]
    fama[0] = prices[0]
    
    for i in range(1, n):
        # Calculate alpha based on cycle period
        # Shorter cycles -> larger alpha (faster response)
        # Longer cycles -> smaller alpha (slower response)
        period = cycle_periods[i]
        alpha = fast_limit / max(period / 2.0, 1.0)
        alpha = np.clip(alpha, slow_limit, fast_limit)
        
        # MAMA: Fast adaptive MA
        mama[i] = alpha * prices[i] + (1 - alpha) * mama[i-1]
        
        # FAMA: Following adaptive MA (slower)
        fama[i] = 0.5 * alpha * mama[i] + (1 - 0.5 * alpha) * fama[i-1]
    
    return pd.DataFrame({
        'mama': mama,
        'fama': fama,
        'cycle_period': cycle_periods,
    })


def instantaneous_trendline(
    prices: np.ndarray,
    smooth_period: int = 6
) -> np.ndarray:
    """Calculate Ehlers Instantaneous Trendline.
    
    A low-lag trendline that adapts to the market's instantaneous characteristics.
    
    Args:
        prices: Price series
        smooth_period: Period for smoothing
        
    Returns:
        Array of trendline values
    """
    n = len(prices)
    trendline = np.zeros(n)
    
    # Initialize
    for i in range(min(4, n)):
        trendline[i] = prices[i]
    
    # Calculate trendline
    for i in range(4, n):
        trendline[i] = (
            (4 * prices[i] + 3 * prices[i-1] + 2 * prices[i-2] + prices[i-3]) / 10.0 +
            (prices[i] - prices[i-4]) / 2.0
        )
    
    return trendline
