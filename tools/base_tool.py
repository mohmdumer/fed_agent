"""
Base Tool Abstract Class

Purpose:
--------
Define the common interface that all tools must implement. This enables
polymorphic tool execution and makes tools easily swappable and extendable.

Tool Interface:
---------------
Each tool implements:
- train(X, y): Train the tool on data
- predict(X): Make predictions
- evaluate(X, y): Evaluate performance
- save(path): Persist model
- load(path): Restore model
- get_info(): Return tool metadata
"""

from abc import ABC, abstractmethod
from typing import Dict, Any, Tuple, Optional
import numpy as np


class BaseTool(ABC):
    """
    Abstract base class for all tools.
    
    All tools must inherit from this class and implement the required methods.
    This ensures consistent interface for tool selection and execution.
    """
    
    def __init__(self, tool_id: int, name: str):
        """
        Initialize tool.
        
        Args:
            tool_id: Unique identifier for tool
            name: Human-readable name for tool
        """
        self.tool_id = tool_id
        self.name = name
        self.is_trained = False
        self.training_history = {}
    
    @abstractmethod
    def train(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        **kwargs
    ) -> Dict[str, Any]:
        """
        Train the tool on labeled data.
        
        Args:
            X_train: Training features (N, D)
            y_train: Training labels (N,)
            **kwargs: Additional training parameters
        
        Returns:
            Dictionary with training results/metrics
        
        Raises:
            NotImplementedError: In abstract class
        """
        raise NotImplementedError
    
    @abstractmethod
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Make predictions on input data.
        
        Args:
            X: Input features (N, D) or (D,)
        
        Returns:
            Predictions (N,) or scalar
        
        Raises:
            NotImplementedError: In abstract class
        """
        raise NotImplementedError
    
    @abstractmethod
    def evaluate(
        self,
        X_test: np.ndarray,
        y_test: np.ndarray,
    ) -> Dict[str, float]:
        """
        Evaluate tool performance on test data.
        
        Args:
            X_test: Test features
            y_test: Test labels
        
        Returns:
            Dictionary with evaluation metrics
        
        Raises:
            NotImplementedError: In abstract class
        """
        raise NotImplementedError
    
    @abstractmethod
    def save(self, path: str) -> None:
        """
        Save tool model to disk.
        
        Args:
            path: Where to save the model
        
        Raises:
            NotImplementedError: In abstract class
        """
        raise NotImplementedError
    
    @abstractmethod
    def load(self, path: str) -> None:
        """
        Load tool model from disk.
        
        Args:
            path: Where to load the model from
        
        Raises:
            NotImplementedError: In abstract class
        """
        raise NotImplementedError
    
    def predict_with_confidence(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Make predictions with confidence scores.
        
        Default implementation uses uniform confidence for backward compatibility.
        Override in subclasses for actual confidence scores.
        
        Args:
            X: Input features
        
        Returns:
            Tuple of (predictions, confidence_scores) where confidence in [0, 1]
        """
        predictions = self.predict(X)
        confidence = np.ones_like(predictions, dtype=np.float32) * 0.5
        return predictions, confidence
    
    def get_info(self) -> Dict[str, Any]:
        """
        Get tool metadata and information.
        
        Returns:
            Dictionary with tool information
        """
        return {
            'tool_id': self.tool_id,
            'name': self.name,
            'is_trained': self.is_trained,
            'training_history': self.training_history,
        }
    
    def __repr__(self) -> str:
        """String representation."""
        return f"{self.__class__.__name__}(id={self.tool_id}, name='{self.name}')"
    
    def __str__(self) -> str:
        """Human-readable representation."""
        status = "trained" if self.is_trained else "untrained"
        return f"{self.name} ({status})"
