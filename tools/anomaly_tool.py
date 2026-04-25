"""
Anomaly Detection Tool

Purpose:
--------
Detect anomalous network traffic patterns using Isolation Forest algorithm.
Suitable for high-dimensional data and unsupervised/semi-supervised scenarios.

Features:
---------
- Isolation Forest for anomaly detection
- Configurable contamination ratio
- Anomaly score output
- Fast inference
"""

import numpy as np
from typing import Dict, Any, Tuple
import joblib
from pathlib import Path
from sklearn.ensemble import IsolationForest
from .base_tool import BaseTool


class AnomalyDetectorTool(BaseTool):
    """
    Anomaly detection tool using Isolation Forest.
    
    Learns patterns from normal traffic (label 0) and detects anomalies
    (labels 1+) based on deviation from normal patterns.
    """
    
    def __init__(
        self,
        tool_id: int = 1,
        name: str = "AnomalyDetector",
        contamination: float = 0.1,
        n_estimators: int = 100,
    ):
        """
        Initialize anomaly detector.
        
        Args:
            tool_id: Unique tool ID
            name: Tool name
            contamination: Expected contamination ratio (default 0.1 = 10%)
            n_estimators: Number of trees in forest
        """
        super().__init__(tool_id, name)
        self.contamination = contamination
        self.n_estimators = n_estimators
        self.model = None
    
    def train(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        **kwargs
    ) -> Dict[str, Any]:
        """
        Train Isolation Forest on data.
        
        Args:
            X_train: Training features (N, D)
            y_train: Training labels (N,)
            **kwargs: Additional parameters
        
        Returns:
            Dictionary with training results
        """
        # Create and train model
        self.model = IsolationForest(
            contamination=self.contamination,
            n_estimators=self.n_estimators,
            random_state=42,
            n_jobs=-1,
        )
        
        # Fit on all data (unsupervised)
        self.model.fit(X_train)
        self.is_trained = True
        
        # Compute training scores
        train_scores = self.model.score_samples(X_train)
        train_predictions = self.model.predict(X_train)  # -1 for anomaly, 1 for normal
        
        num_anomalies = np.sum(train_predictions == -1)
        
        self.training_history = {
            'num_samples': len(X_train),
            'num_features': X_train.shape[1],
            'detected_anomalies': int(num_anomalies),
            'mean_score': float(np.mean(train_scores)),
        }
        
        print(f"Trained {self.name}: {len(X_train)} samples, "
              f"detected {num_anomalies} anomalies")
        
        return {
            'status': 'trained',
            'num_samples': len(X_train),
            'anomalies_found': num_anomalies,
        }
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Predict anomalies (binary classification).
        
        Args:
            X: Input features (N, D) or (D,)
        
        Returns:
            Binary predictions (0=normal, 1=anomaly)
        """
        if self.model is None:
            raise ValueError("Tool not trained. Call train() first.")
        
        # Handle single sample
        if X.ndim == 1:
            X = X.reshape(1, -1)
        
        # Isolation Forest returns -1 for anomaly, 1 for normal
        predictions = self.model.predict(X)
        # Convert to 0=normal, 1=anomaly
        predictions = ((predictions == -1) * 1).astype(np.int64)
        
        return predictions
    
    def predict_with_confidence(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Predict with confidence scores.
        
        Args:
            X: Input features
        
        Returns:
            Tuple of (predictions, confidence_scores)
        """
        if X.ndim == 1:
            X = X.reshape(1, -1)
        
        # Get anomaly scores (more negative = more anomalous)
        scores = self.model.score_samples(X)
        
        # Convert scores to confidence [0, 1]
        # Normalize so that most scores fall in reasonable range
        confidence = 1.0 / (1.0 + np.exp(scores))  # Sigmoid-like transformation
        confidence = confidence.astype(np.float32)
        
        # Predictions
        predictions = self.predict(X)
        
        return predictions, confidence
    
    def evaluate(
        self,
        X_test: np.ndarray,
        y_test: np.ndarray,
    ) -> Dict[str, float]:
        """
        Evaluate performance on test data.
        
        Args:
            X_test: Test features
            y_test: Test labels (0=normal, 1+=anomaly)
        
        Returns:
            Dictionary with metrics
        """
        from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
        
        predictions = self.predict(X_test)
        
        # Convert labels to binary (0=normal, 1=any anomaly)
        y_test_binary = (y_test > 0).astype(np.int64)
        
        accuracy = accuracy_score(y_test_binary, predictions)
        precision = precision_score(y_test_binary, predictions, zero_division=0)
        recall = recall_score(y_test_binary, predictions, zero_division=0)
        f1 = f1_score(y_test_binary, predictions, zero_division=0)
        
        return {
            'accuracy': float(accuracy),
            'precision': float(precision),
            'recall': float(recall),
            'f1_score': float(f1),
        }
    
    def get_anomaly_scores(self, X: np.ndarray) -> np.ndarray:
        """
        Get raw anomaly scores (not normalized).
        
        Args:
            X: Input features
        
        Returns:
            Anomaly scores (more negative = more anomalous)
        """
        if self.model is None:
            raise ValueError("Tool not trained")
        
        return self.model.score_samples(X)
    
    def save(self, path: str) -> None:
        """Save trained model."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        
        joblib.dump({
            'model': self.model,
            'contamination': self.contamination,
            'n_estimators': self.n_estimators,
        }, path)
        print(f"Saved {self.name} to {path}")
    
    def load(self, path: str) -> None:
        """Load trained model."""
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Model not found at {path}")
        
        data = joblib.load(path)
        self.model = data['model']
        self.contamination = data['contamination']
        self.n_estimators = data['n_estimators']
        self.is_trained = True
        print(f"Loaded {self.name} from {path}")
