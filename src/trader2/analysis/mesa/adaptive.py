"""Adaptive parameter tuning based on MESA cycle detection.

This module provides the key innovation of the system: using MESA-detected
cycle periods to dynamically tune Kalman filter parameters for optimal
performance across different market regimes.
"""

import numpy as np
from typing import Dict, Tuple


def cycle_to_noise_mapping(
    cycle_period: float,
    min_cycle: float = 8.0,
    max_cycle: float = 100.0,
    min_noise: float = 0.001,
    max_noise: float = 0.1
) -> float:
    """Map detected cycle period to process noise level.
    
    The mapping follows the principle:
    - Short cycles (fast-changing markets) → High process noise (fast adaptation)
    - Long cycles (slow-changing markets) → Low process noise (smooth tracking)
    
    Args:
        cycle_period: Detected cycle period in bars
        min_cycle: Minimum expected cycle period
        max_cycle: Maximum expected cycle period
        min_noise: Minimum process noise (for long cycles)
        max_noise: Maximum process noise (for short cycles)
        
    Returns:
        Process noise level for Kalman filter
    """
    # Normalize cycle period to [0, 1]
    normalized = (cycle_period - min_cycle) / (max_cycle - min_cycle)
    normalized = np.clip(normalized, 0, 1)
    
    # Invert: short cycles -> high noise
    # Use exponential mapping for better sensitivity
    noise_factor = 1 - normalized
    process_noise = min_noise + (max_noise - min_noise) * (noise_factor ** 2)
    
    return float(process_noise)


def adaptive_kalman_parameters(
    cycle_period: float,
    base_process_noise: float = 0.01,
    base_measurement_noise: float = 0.1,
    adaptation_strength: float = 1.0
) -> Dict[str, float]:
    """Calculate adaptive Kalman filter parameters based on cycle period.
    
    Args:
        cycle_period: Detected cycle period in bars
        base_process_noise: Base process noise level
        base_measurement_noise: Base measurement noise level
        adaptation_strength: Strength of adaptation (0-2)
            0 = no adaptation
            1 = standard adaptation
            2 = aggressive adaptation
            
    Returns:
        Dictionary with 'process_noise' and 'measurement_noise' keys
    """
    # Map cycle to noise using standard thresholds
    if cycle_period < 15:
        # Very short cycles: High responsiveness
        noise_multiplier = 5.0
    elif cycle_period < 25:
        # Short cycles: Moderate-high responsiveness
        noise_multiplier = 2.0
    elif cycle_period < 50:
        # Medium cycles: Standard responsiveness
        noise_multiplier = 1.0
    elif cycle_period < 75:
        # Long cycles: Lower responsiveness
        noise_multiplier = 0.5
    else:
        # Very long cycles: Very low responsiveness
        noise_multiplier = 0.1
    
    # Apply adaptation strength
    noise_multiplier = 1 + (noise_multiplier - 1) * adaptation_strength
    
    # Calculate adapted parameters
    adapted_process_noise = base_process_noise * noise_multiplier
    
    # Measurement noise stays relatively constant, but can be slightly adjusted
    adapted_measurement_noise = base_measurement_noise
    
    return {
        'process_noise': adapted_process_noise,
        'measurement_noise': adapted_measurement_noise,
    }


def regime_classification(
    cycle_period: float,
    cycle_strength: float = 1.0
) -> str:
    """Classify market regime based on cycle characteristics.
    
    Args:
        cycle_period: Detected cycle period
        cycle_strength: Strength/confidence of cycle detection (0-1)
        
    Returns:
        Regime classification: 'trending', 'cycling', 'choppy', 'ranging'
    """
    if cycle_strength < 0.3:
        return 'choppy'  # Weak cycle detection -> noisy market
    
    if cycle_period < 20:
        return 'choppy'  # Very short cycles -> choppy
    elif cycle_period < 40:
        return 'cycling'  # Short-medium cycles -> cycling market
    elif cycle_period < 70:
        return 'ranging'  # Medium-long cycles -> ranging market
    else:
        return 'trending'  # Long cycles -> trending market


def calculate_optimal_lookback(
    cycle_period: float,
    multiplier: float = 2.0
) -> int:
    """Calculate optimal lookback period based on cycle.
    
    Many indicators benefit from lookback periods that are a multiple
    of the dominant cycle period.
    
    Args:
        cycle_period: Detected cycle period
        multiplier: Multiple of cycle period to use
        
    Returns:
        Optimal lookback period (integer)
    """
    return int(np.round(cycle_period * multiplier))


def adaptive_threshold(
    cycle_period: float,
    base_threshold: float = 2.0,
    min_threshold: float = 1.5,
    max_threshold: float = 3.0
) -> float:
    """Calculate adaptive entry/exit threshold based on cycle period.
    
    In different market regimes, different thresholds may be optimal:
    - Short cycles (choppy): Higher thresholds (avoid false signals)
    - Long cycles (trending): Lower thresholds (capture moves earlier)
    
    Args:
        cycle_period: Detected cycle period
        base_threshold: Base threshold level
        min_threshold: Minimum threshold
        max_threshold: Maximum threshold
        
    Returns:
        Adaptive threshold
    """
    if cycle_period < 20:
        # Short cycles: Higher threshold to avoid whipsaws
        threshold = base_threshold * 1.3
    elif cycle_period < 50:
        # Medium cycles: Standard threshold
        threshold = base_threshold
    else:
        # Long cycles: Lower threshold to enter earlier
        threshold = base_threshold * 0.8
    
    return float(np.clip(threshold, min_threshold, max_threshold))


def cycle_phase_signal(
    current_phase: float,
    lead_phase: float,
    sine: float,
    lead_sine: float
) -> Tuple[str, float]:
    """Generate trading signal based on MESA sine wave phase.
    
    Args:
        current_phase: Current instantaneous phase
        lead_phase: Leading phase
        sine: Current sine value
        lead_sine: Leading sine value
        
    Returns:
        Tuple of (signal, confidence)
        signal: 'BUY', 'SELL', or 'HOLD'
        confidence: 0-1
    """
    # Detect crossovers
    if sine < 0 and lead_sine > 0:
        # Turning up from bottom
        return 'BUY', 0.8
    elif sine > 0 and lead_sine < 0:
        # Turning down from top
        return 'SELL', 0.8
    elif abs(sine) > 0.8:
        # Near extremes -> reversal likely
        if sine > 0.8:
            return 'SELL', 0.6
        else:
            return 'BUY', 0.6
    else:
        return 'HOLD', 0.3


def market_synchronization(
    cycles: np.ndarray,
    window: int = 20
) -> float:
    """Calculate market synchronization metric.
    
    Measures how stable the cycle period has been over recent history.
    High synchronization = stable cycling behavior
    Low synchronization = chaotic/transitioning behavior
    
    Args:
        cycles: Array of detected cycle periods
        window: Lookback window
        
    Returns:
        Synchronization metric (0-1)
    """
    if len(cycles) < window:
        return 0.5
    
    recent_cycles = cycles[-window:]
    
    # Calculate coefficient of variation (lower = more synchronized)
    mean_cycle = np.mean(recent_cycles)
    std_cycle = np.std(recent_cycles)
    
    if mean_cycle == 0:
        return 0.5
    
    cv = std_cycle / mean_cycle
    
    # Map CV to 0-1 (lower CV = higher synchronization)
    # CV > 0.3 is considered desynchronized
    synchronization = 1 - np.clip(cv / 0.3, 0, 1)
    
    return float(synchronization)
