"""Adaptive Kalman filter for price tracking and state estimation.

This module implements an adaptive Kalman filter that can dynamically adjust
its process and measurement noise parameters based on market conditions.
"""

import numpy as np
from filterpy.kalman import KalmanFilter
from typing import Optional, Tuple
import pandas as pd


class AdaptiveKalmanFilter:
    """Adaptive Kalman filter for time series tracking.
    
    The filter tracks a position-velocity state model:
    - State vector: [position, velocity]
    - Measurement: position only
    
    The process noise can be adapted based on external signals (e.g., MESA cycle period)
    to improve tracking performance in different market regimes.
    
    Attributes:
        kf: FilterPy KalmanFilter instance
        process_noise: Current process noise level
        measurement_noise: Current measurement noise level
        states_history: History of state estimates
        covariance_history: History of state covariance matrices
    """
    
    def __init__(
        self,
        initial_state: float,
        initial_velocity: float = 0.0,
        process_noise: float = 0.01,
        measurement_noise: float = 0.1,
        dt: float = 1.0,
    ):
        """Initialize the adaptive Kalman filter.
        
        Args:
            initial_state: Initial position estimate
            initial_velocity: Initial velocity estimate
            process_noise: Initial process noise covariance
            measurement_noise: Initial measurement noise variance
            dt: Time step (default: 1.0 for discrete observations)
        """
        self.dt = dt
        self.process_noise = process_noise
        self.measurement_noise = measurement_noise
        
        # Initialize filterpy Kalman filter
        # 2 state dimensions (position, velocity), 1 measurement dimension (position)
        self.kf = KalmanFilter(dim_x=2, dim_z=1)
        
        # State vector: [position, velocity]
        self.kf.x = np.array([[initial_state], [initial_velocity]])
        
        # State transition matrix (constant velocity model)
        self.kf.F = np.array([
            [1, dt],
            [0, 1]
        ])
        
        # Measurement function (measure position only)
        self.kf.H = np.array([[1, 0]])
        
        # Process noise covariance matrix
        self._update_process_noise(process_noise)
        
        # Measurement noise covariance
        self.kf.R = np.array([[measurement_noise]])
        
        # Initial state covariance (high uncertainty)
        self.kf.P = np.eye(2) * 100
        
        # History tracking
        self.states_history = []
        self.covariance_history = []
        self.measurements_history = []
        self.predictions_history = []
        
    def _update_process_noise(self, process_noise: float) -> None:
        """Update the process noise covariance matrix.
        
        Args:
            process_noise: Process noise level
        """
        # Process noise covariance matrix (Q)
        # Using continuous white noise model
        dt = self.dt
        self.kf.Q = np.array([
            [dt**3/3, dt**2/2],
            [dt**2/2, dt]
        ]) * process_noise
        self.process_noise = process_noise
    
    def predict(self) -> Tuple[float, float]:
        """Predict the next state without a measurement.
        
        Returns:
            Tuple of (position, velocity) predictions
        """
        self.kf.predict()
        return float(self.kf.x[0]), float(self.kf.x[1])
    
    def update(self, measurement: float) -> Tuple[float, float]:
        """Update the filter with a new measurement.
        
        Args:
            measurement: Observed value (e.g., price)
            
        Returns:
            Tuple of (filtered_position, filtered_velocity)
        """
        # Predict step
        self.kf.predict()
        predicted_position = float(self.kf.x[0])
        
        # Update step
        self.kf.update(np.array([[measurement]]))
        
        # Extract state estimates
        position = float(self.kf.x[0])
        velocity = float(self.kf.x[1])
        
        # Store history
        self.states_history.append([position, velocity])
        self.covariance_history.append(self.kf.P.copy())
        self.measurements_history.append(measurement)
        self.predictions_history.append(predicted_position)
        
        return position, velocity
    
    def filter_series(self, measurements: np.ndarray) -> pd.DataFrame:
        """Filter a complete time series.
        
        Args:
            measurements: Array of measurements
            
        Returns:
            DataFrame with columns: measurement, position, velocity, position_std, 
            prediction_error
        """
        results = []
        
        for measurement in measurements:
            position, velocity = self.update(measurement)
            position_std = np.sqrt(self.kf.P[0, 0])
            
            # Prediction error (innovation)
            prediction_error = measurement - self.predictions_history[-1]
            
            results.append({
                'measurement': measurement,
                'position': position,
                'velocity': velocity,
                'position_std': position_std,
                'prediction_error': prediction_error,
            })
        
        return pd.DataFrame(results)
    
    def adapt_process_noise(self, factor: float) -> None:
        """Adapt the process noise based on external signal.
        
        This method allows the filter to become more or less responsive
        based on detected market conditions (e.g., cycle period from MESA).
        
        Args:
            factor: Multiplicative factor to adjust process noise
                   factor > 1: More responsive (higher noise, faster adaptation)
                   factor < 1: Less responsive (lower noise, smoother tracking)
        """
        new_noise = self.process_noise * factor
        self._update_process_noise(new_noise)
    
    def set_process_noise_from_cycle(self, cycle_period: float) -> None:
        """Set process noise based on detected cycle period.
        
        Maps cycle period to process noise level:
        - Short cycles (< 20) -> High noise (fast adaptation)
        - Medium cycles (20-50) -> Medium noise
        - Long cycles (> 50) -> Low noise (smooth tracking)
        
        Args:
            cycle_period: Detected cycle period in bars
        """
        if cycle_period < 20:
            # Short cycles: High adaptability
            target_noise = 0.1
        elif cycle_period < 50:
            # Medium cycles: Moderate adaptability
            target_noise = 0.01
        else:
            # Long cycles: Low adaptability (smooth tracking)
            target_noise = 0.001
        
        self._update_process_noise(target_noise)
    
    def get_current_state(self) -> Tuple[float, float, float]:
        """Get the current state estimate with uncertainty.
        
        Returns:
            Tuple of (position, velocity, position_std)
        """
        position = float(self.kf.x[0])
        velocity = float(self.kf.x[1])
        position_std = np.sqrt(self.kf.P[0, 0])
        return position, velocity, position_std
    
    def predict_ahead(self, steps: int = 1) -> Tuple[float, float]:
        """Predict multiple steps ahead without updating.
        
        Args:
            steps: Number of steps to predict ahead
            
        Returns:
            Tuple of (position, velocity) predictions
        """
        # Create temporary copy
        x_pred = self.kf.x.copy()
        F = self.kf.F
        
        # Propagate forward
        for _ in range(steps):
            x_pred = F @ x_pred
        
        return float(x_pred[0]), float(x_pred[1])
    
    def reset(self, initial_state: float, initial_velocity: float = 0.0) -> None:
        """Reset the filter to a new initial state.
        
        Args:
            initial_state: New initial position
            initial_velocity: New initial velocity
        """
        self.kf.x = np.array([[initial_state], [initial_velocity]])
        self.kf.P = np.eye(2) * 100
        self.states_history = []
        self.covariance_history = []
        self.measurements_history = []
        self.predictions_history = []
    
    def get_tracking_error(self) -> float:
        """Calculate the mean absolute tracking error.
        
        Returns:
            Mean absolute error between measurements and filtered positions
        """
        if not self.measurements_history:
            return 0.0
        
        measurements = np.array(self.measurements_history)
        positions = np.array([s[0] for s in self.states_history])
        
        return float(np.mean(np.abs(measurements - positions)))
    
    def get_prediction_error_std(self) -> float:
        """Calculate the standard deviation of prediction errors (innovations).
        
        Returns:
            Standard deviation of prediction errors
        """
        if len(self.predictions_history) < 2:
            return 0.0
        
        measurements = np.array(self.measurements_history)
        predictions = np.array(self.predictions_history)
        errors = measurements - predictions
        
        return float(np.std(errors))


def kalman_smooth_series(
    data: np.ndarray,
    process_noise: float = 0.01,
    measurement_noise: float = 0.1,
) -> pd.DataFrame:
    """Convenience function to apply Kalman filter to a series.
    
    Args:
        data: Time series data to filter
        process_noise: Process noise level
        measurement_noise: Measurement noise level
        
    Returns:
        DataFrame with filtered results
    """
    if len(data) == 0:
        return pd.DataFrame()
    
    kf = AdaptiveKalmanFilter(
        initial_state=float(data[0]),
        process_noise=process_noise,
        measurement_noise=measurement_noise,
    )
    
    return kf.filter_series(data)
