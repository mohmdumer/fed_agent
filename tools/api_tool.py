"""
Simulated API/Database Tool

Purpose:
--------
Simulate an external API or database lookup for additional context.
This tool represents reaching out to external services for additional
information when local tools are uncertain.

Features:
---------
- Simulated API cache/database
- Configurable response patterns
- Network simulation
- Cache hit/miss tracking
"""

import numpy as np
import hashlib
from typing import Dict, Any, Tuple
import joblib
from pathlib import Path
from .base_tool import BaseTool


class APITool(BaseTool):
    """
    Simulated external API/database tool.
    
    Represents calling an external service or database to get additional
    context for anomalous traffic patterns. In reality, this would be
    fingerprint matching, reputation checking, etc.
    """
    
    def __init__(
        self,
        tool_id: int = 3,
        name: str = "APILookup",
        cache_size: int = 1000,
        timeout: float = 5.0,
    ):
        """
        Initialize API tool.
        
        Args:
            tool_id: Unique tool ID
            name: Tool name
            cache_size: Maximum cache entries
            timeout: Simulated timeout in seconds
        """
        super().__init__(tool_id, name)
        self.cache_size = cache_size
        self.timeout = timeout
        self.knowledge_base = {}  # Simulated knowledge base
        self.cache = {}  # Query cache
        self.stats = {
            'total_queries': 0,
            'cache_hits': 0,
            'cache_misses': 0,
        }
    
    def train(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        **kwargs
    ) -> Dict[str, Any]:
        """
        Build simulated knowledge base from training data.
        
        Args:
            X_train: Training features (N, D)
            y_train: Training labels (N,)
            **kwargs: Additional parameters
        
        Returns:
            Dictionary with training results
        """
        # Build knowledge base from training data
        for i, (x, y) in enumerate(zip(X_train, y_train)):
            # Create a "fingerprint" as hash of features
            fingerprint = self._compute_fingerprint(x)
            
            # Store in knowledge base
            if fingerprint not in self.knowledge_base:
                self.knowledge_base[fingerprint] = {
                    'label': int(y),
                    'count': 1,
                    'mean_features': x.copy(),
                }
            else:
                self.knowledge_base[fingerprint]['count'] += 1
                # Update mean
                old_mean = self.knowledge_base[fingerprint]['mean_features']
                count = self.knowledge_base[fingerprint]['count']
                self.knowledge_base[fingerprint]['mean_features'] = \
                    (old_mean * (count - 1) + x) / count
        
        self.is_trained = True
        
        self.training_history = {
            'num_samples': len(X_train),
            'num_fingerprints': len(self.knowledge_base),
            'knowledge_base_size': len(self.knowledge_base),
        }
        
        print(f"Trained {self.name}: {len(self.knowledge_base)} unique fingerprints")
        
        return {
            'status': 'trained',
            'fingerprints': len(self.knowledge_base),
        }
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Query API/database for predictions.
        
        Args:
            X: Input features (N, D) or (D,)
        
        Returns:
            Predicted labels from "API"
        """
        if not self.is_trained:
            raise ValueError("Tool not trained. Call train() first.")
        
        # Handle single sample
        if X.ndim == 1:
            X = X.reshape(1, -1)
        
        predictions = []
        for x in X:
            pred = self._query_api(x)
            predictions.append(pred)
        
        return np.array(predictions)
    
    def predict_with_confidence(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Predict with confidence (cache hit confidence).
        
        Args:
            X: Input features
        
        Returns:
            Tuple of (predictions, confidence_scores)
        """
        if X.ndim == 1:
            X = X.reshape(1, -1)
        
        predictions = []
        confidences = []
        
        for x in X:
            fingerprint = self._compute_fingerprint(x)
            pred = self._query_api(x)
            
            # Confidence based on cache hit and knowledge base entry frequency
            if fingerprint in self.knowledge_base:
                count = self.knowledge_base[fingerprint]['count']
                confidence = min(1.0, count / 10.0)  # Normalize by typical count
            else:
                confidence = 0.3  # Low confidence for unknown
            
            predictions.append(pred)
            confidences.append(confidence)
        
        return np.array(predictions), np.array(confidences, dtype=np.float32)
    
    def evaluate(
        self,
        X_test: np.ndarray,
        y_test: np.ndarray,
    ) -> Dict[str, float]:
        """
        Evaluate API tool performance.
        
        Args:
            X_test: Test features
            y_test: Test labels
        
        Returns:
            Dictionary with metrics
        """
        from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
        
        predictions = self.predict(X_test)
        
        # Convert to binary (0=normal, 1=anomaly)
        y_test_binary = (y_test > 0).astype(np.int64)
        pred_binary = (predictions > 0).astype(np.int64)
        
        accuracy = accuracy_score(y_test_binary, pred_binary)
        precision = precision_score(y_test_binary, pred_binary, zero_division=0)
        recall = recall_score(y_test_binary, pred_binary, zero_division=0)
        f1 = f1_score(y_test_binary, pred_binary, zero_division=0)
        
        return {
            'accuracy': float(accuracy),
            'precision': float(precision),
            'recall': float(recall),
            'f1_score': float(f1),
            'cache_hit_rate': self.get_cache_hit_rate(),
        }
    
    def _compute_fingerprint(self, x: np.ndarray, bits: int = 16) -> str:
        """
        Compute feature fingerprint (quantized hash).
        
        Args:
            x: Feature vector
            bits: Quantization bits
        
        Returns:
            Fingerprint string
        """
        # Quantize features
        quantized = np.round(x * (2 ** bits)).astype(np.int32)
        
        # Create hash
        hash_str = hashlib.md5(quantized.tobytes()).hexdigest()[:8]
        return hash_str
    
    def _query_api(self, x: np.ndarray) -> int:
        """
        Simulate API query.
        
        Args:
            x: Feature vector
        
        Returns:
            Predicted label from "API"
        """
        fingerprint = self._compute_fingerprint(x)
        self.stats['total_queries'] += 1
        
        # Check cache first
        if fingerprint in self.cache:
            self.stats['cache_hits'] += 1
            return self.cache[fingerprint]
        
        # Query knowledge base
        self.stats['cache_misses'] += 1
        
        if fingerprint in self.knowledge_base:
            result = self.knowledge_base[fingerprint]['label']
        else:
            # Default response for unknown
            result = 0  # Assume normal if not in database
        
        # Cache result (with size limit)
        if len(self.cache) < self.cache_size:
            self.cache[fingerprint] = result
        
        return result
    
    def get_cache_hit_rate(self) -> float:
        """Get cache hit rate."""
        total = self.stats['total_queries']
        if total == 0:
            return 0.0
        return self.stats['cache_hits'] / total
    
    def get_stats(self) -> Dict[str, Any]:
        """Get tool statistics."""
        return {
            **self.stats,
            'cache_hit_rate': self.get_cache_hit_rate(),
            'knowledge_base_size': len(self.knowledge_base),
            'cache_size': len(self.cache),
        }
    
    def save(self, path: str) -> None:
        """Save tool state."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        
        joblib.dump({
            'knowledge_base': self.knowledge_base,
            'cache': self.cache,
            'stats': self.stats,
            'cache_size': self.cache_size,
            'timeout': self.timeout,
        }, path)
        print(f"Saved {self.name} to {path}")
    
    def load(self, path: str) -> None:
        """Load tool state."""
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Model not found at {path}")
        
        data = joblib.load(path)
        self.knowledge_base = data['knowledge_base']
        self.cache = data['cache']
        self.stats = data['stats']
        self.cache_size = data['cache_size']
        self.timeout = data['timeout']
        self.is_trained = True
        print(f"Loaded {self.name} from {path}")
