"""
Statistical Analysis Tool

Purpose:
--------
Analyze traffic patterns using statistical features without explicit model training.
Provides descriptive statistics and anomaly detection based on statistical properties.

Features:
---------
- Compute min, max, mean, median, std, percentiles
- Compare to baseline statistics
- Detect anomalies via statistical deviation
- No ML model required (deterministic)
"""

import numpy as np
from typing import Dict, Any, Tuple
import joblib
from pathlib import Path
from .base_tool import BaseTool


class StatsAnalyzerTool(BaseTool):
    """
    Statistical analysis tool for traffic pattern detection.
    
    Computes and stores statistical properties of normal traffic, then uses
    these as baselines to detect anomalies via statistical deviation.
    """
    
    def __init__(self, tool_id: int = 0, name: str = "StatsAnalyzer"):
        """Initialize stats tool."""
        super().__init__(tool_id, name)
        self.baseline_stats = None
        self.window_size = 50
    
    def train(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        window_size: int = 50,
        **kwargs
    ) -> Dict[str, Any]:
        """
        Compute baseline statistics from training data.
        
        Args:
            X_train: Training features (N, D)
            y_train: Training labels (N,)
            window_size: Window size for statistics
            **kwargs: Additional parameters
        
        Returns:
            Dictionary with training results
        """
        self.window_size = window_size
        
        # Filter normal traffic (label 0)
        normal_mask = y_train == 0
        X_normal = X_train[normal_mask]
        
        # Compute baseline statistics
        self.baseline_stats = self._compute_statistics(X_normal)
        self.is_trained = True
        
        self.training_history = {
            'num_samples': len(X_normal),
            'num_features': X_train.shape[1],
            'baseline_computed': True,
        }
        
        print(f"Trained {self.name}: {len(X_normal)} normal samples analyzed")
        return {'status': 'trained', 'num_normal_samples': len(X_normal)}
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Predict anomaly score based on statistical deviation.
        
        Args:
            X: Input features (N, D) or (D,)
        
        Returns:
            Binary predictions (0=normal, 1=anomaly)
        """
        if self.baseline_stats is None:
            raise ValueError("Tool not trained. Call train() first.")
        
        # Handle single sample
        if X.ndim == 1:
            X = X.reshape(1, -1)
        
        anomaly_scores = self._compute_deviation(X)
        
        # Threshold: deviation > 2.5 std is anomalous
        threshold = 2.5
        predictions = (anomaly_scores > threshold).astype(np.int64)
        
        return predictions
    
    def predict_with_confidence(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Predict with confidence based on deviation magnitude.
        
        Args:
            X: Input features
        
        Returns:
            Tuple of (predictions, confidence_scores)
        """
        if X.ndim == 1:
            X = X.reshape(1, -1)
        
        anomaly_scores = self._compute_deviation(X)
        
        # Normalize scores to confidence [0, 1]
        confidence = np.clip(anomaly_scores / 10.0, 0, 1).astype(np.float32)
        
        threshold = 2.5
        predictions = (anomaly_scores > threshold).astype(np.int64)
        
        return predictions, confidence
    
    def evaluate(
        self,
        X_test: np.ndarray,
        y_test: np.ndarray,
    ) -> Dict[str, float]:
        """
        Evaluate tool performance.
        
        Args:
            X_test: Test features
            y_test: Test labels (0=normal, 1=anomaly)
        
        Returns:
            Dictionary with metrics
        """
        from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
        
        predictions = self.predict(X_test)
        
        # Classification metrics (handle both binary and multiclass)
        accuracy = accuracy_score(y_test, predictions)
        precision = precision_score(y_test, predictions, zero_division=0, average='weighted')
        recall = recall_score(y_test, predictions, zero_division=0, average='weighted')
        f1 = f1_score(y_test, predictions, zero_division=0, average='weighted')
        
        return {
            'accuracy': float(accuracy),
            'precision': float(precision),
            'recall': float(recall),
            'f1_score': float(f1),
        }
    
    def _compute_statistics(self, X: np.ndarray) -> Dict[str, np.ndarray]:
        """
        Compute baseline statistics for features.
        
        Args:
            X: Feature matrix (N, D)
        
        Returns:
            Dictionary with statistics
        """
        stats = {
            'mean': np.mean(X, axis=0),
            'std': np.std(X, axis=0),
            'median': np.median(X, axis=0),
            'min': np.min(X, axis=0),
            'max': np.max(X, axis=0),
            'q25': np.percentile(X, 25, axis=0),
            'q75': np.percentile(X, 75, axis=0),
        }
        
        return stats
    
    def _compute_deviation(self, X: np.ndarray) -> np.ndarray:
        """
        Compute deviation from baseline statistics.
        
        Args:
            X: Input features (N, D)
        
        Returns:
            Anomaly scores (N,)
        """
        # Compute per-feature deviation
        mean_diff = np.abs(X - self.baseline_stats['mean'])
        std_diff = mean_diff / (self.baseline_stats['std'] + 1e-8)
        
        # Max deviation per sample
        anomaly_scores = np.max(std_diff, axis=1)
        
        return anomaly_scores
    
    def save(self, path: str) -> None:
        """Save baseline statistics."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        
        joblib.dump({
            'baseline_stats': self.baseline_stats,
            'window_size': self.window_size,
        }, path)
        print(f"Saved {self.name} to {path}")
    
    def load(self, path: str) -> None:
        """Load baseline statistics."""
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Model not found at {path}")
        
        data = joblib.load(path)
        self.baseline_stats = data['baseline_stats']
        self.window_size = data['window_size']
        self.is_trained = True
        print(f"Loaded {self.name} from {path}")
