"""
Attack Classifier Tool

Purpose:
--------
Classify network traffic into specific attack types using Random Forest.
Handles multi-class classification for different attack scenarios.

Features:
---------
- Random Forest classifier for attack type identification
- Multi-class support (normal, mirai, gafgyt, etc.)
- Feature importance analysis
- Calibrated probability estimates
"""

import numpy as np
from typing import Dict, Any, Tuple
import joblib
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from .base_tool import BaseTool


class ClassifierTool(BaseTool):
    """
    Attack classification tool using Random Forest.
    
    Identifies specific attack types in network traffic.
    Trained on labeled attack data to classify new traffic.
    """
    
    def __init__(
        self,
        tool_id: int = 2,
        name: str = "AttackClassifier",
        n_estimators: int = 100,
        max_depth: int = 10,
    ):
        """
        Initialize classifier.
        
        Args:
            tool_id: Unique tool ID
            name: Tool name
            n_estimators: Number of trees
            max_depth: Maximum tree depth
        """
        super().__init__(tool_id, name)
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.model = None
        self.label_encoder = LabelEncoder()
        self.classes = None
        self.feature_importance = None
    
    def train(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        **kwargs
    ) -> Dict[str, Any]:
        """
        Train Random Forest classifier.
        
        Args:
            X_train: Training features (N, D)
            y_train: Training labels (N,)
            **kwargs: Additional parameters
        
        Returns:
            Dictionary with training results
        """
        # Encode labels
        y_encoded = self.label_encoder.fit_transform(y_train)
        self.classes = self.label_encoder.classes_
        
        # Create and train model
        self.model = RandomForestClassifier(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            random_state=42,
            n_jobs=-1,
            min_samples_split=5,
            min_samples_leaf=2,
        )
        
        self.model.fit(X_train, y_encoded)
        self.is_trained = True
        
        # Extract feature importance
        self.feature_importance = self.model.feature_importances_
        
        # Training accuracy
        train_accuracy = self.model.score(X_train, y_encoded)
        
        self.training_history = {
            'num_samples': len(X_train),
            'num_features': X_train.shape[1],
            'num_classes': len(self.classes),
            'train_accuracy': float(train_accuracy),
        }
        
        print(f"Trained {self.name}: {len(X_train)} samples, "
              f"{len(self.classes)} classes, accuracy={train_accuracy:.4f}")
        
        return {
            'status': 'trained',
            'num_samples': len(X_train),
            'num_classes': len(self.classes),
            'accuracy': train_accuracy,
        }
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Predict attack class.
        
        Args:
            X: Input features (N, D) or (D,)
        
        Returns:
            Predicted class labels
        """
        if self.model is None:
            raise ValueError("Tool not trained. Call train() first.")
        
        # Handle single sample
        if X.ndim == 1:
            X = X.reshape(1, -1)
        
        y_encoded = self.model.predict(X)
        y_decoded = self.label_encoder.inverse_transform(y_encoded)
        
        return y_decoded
    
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
        
        # Get probabilities
        probabilities = self.model.predict_proba(X)
        confidence = np.max(probabilities, axis=1).astype(np.float32)
        
        # Get predictions
        predictions = self.predict(X)
        
        return predictions, confidence
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        Get probability predictions for all classes.
        
        Args:
            X: Input features
        
        Returns:
            Probability matrix (N, num_classes)
        """
        if self.model is None:
            raise ValueError("Tool not trained")
        
        if X.ndim == 1:
            X = X.reshape(1, -1)
        
        return self.model.predict_proba(X)
    
    def evaluate(
        self,
        X_test: np.ndarray,
        y_test: np.ndarray,
    ) -> Dict[str, float]:
        """
        Evaluate performance on test data.
        
        Args:
            X_test: Test features
            y_test: Test labels
        
        Returns:
            Dictionary with metrics
        """
        from sklearn.metrics import (
            accuracy_score, precision_score, recall_score, f1_score,
            classification_report
        )
        
        predictions = self.predict(X_test)
        
        accuracy = accuracy_score(y_test, predictions)
        precision = precision_score(y_test, predictions, average='weighted', zero_division=0)
        recall = recall_score(y_test, predictions, average='weighted', zero_division=0)
        f1 = f1_score(y_test, predictions, average='weighted', zero_division=0)
        
        return {
            'accuracy': float(accuracy),
            'precision': float(precision),
            'recall': float(recall),
            'f1_score': float(f1),
        }
    
    def get_feature_importance(self, top_k: int = 10) -> Dict[int, float]:
        """
        Get most important features.
        
        Args:
            top_k: Number of top features to return
        
        Returns:
            Dictionary of feature_id -> importance
        """
        if self.feature_importance is None:
            raise ValueError("Model not trained")
        
        top_indices = np.argsort(self.feature_importance)[-top_k:][::-1]
        return {
            int(idx): float(self.feature_importance[idx])
            for idx in top_indices
        }
    
    def save(self, path: str) -> None:
        """Save trained model."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        
        joblib.dump({
            'model': self.model,
            'label_encoder': self.label_encoder,
            'classes': self.classes,
            'feature_importance': self.feature_importance,
            'n_estimators': self.n_estimators,
            'max_depth': self.max_depth,
        }, path)
        print(f"Saved {self.name} to {path}")
    
    def load(self, path: str) -> None:
        """Load trained model."""
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Model not found at {path}")
        
        data = joblib.load(path)
        self.model = data['model']
        self.label_encoder = data['label_encoder']
        self.classes = data['classes']
        self.feature_importance = data['feature_importance']
        self.n_estimators = data['n_estimators']
        self.max_depth = data['max_depth']
        self.is_trained = True
        print(f"Loaded {self.name} from {path}")
