"""
Federated Learning Client

Purpose:
--------
Flower-based federated learning client for distributed training.
Each agent acts as a client that:
- Trains locally on its data
- Sends model updates to server
- Receives aggregated models from server

Features:
---------
- Local training integration
- Weight serialization (NumPy ↔ PyTorch)
- Evaluation support
- Configurable training parameters
"""

from typing import Tuple, List, Dict, Any, Optional
import flwr as fl
import numpy as np
import torch
from config import config
from agents import IoTAgent


class FLClient(fl.client.NumPyClient):
    """
    Federated learning client for IoT agent.
    
    Wraps agent's local training for FL framework.
    """
    
    def __init__(
        self,
        agent: IoTAgent,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
    ):
        """
        Initialize FL client.
        
        Args:
            agent: IoTAgent instance
            X_train: Training features
            y_train: Training labels (raw class labels)
            X_val: Optional validation features
            y_val: Optional validation labels
        """
        self.agent = agent
        self.X_train = X_train
        self.y_train = y_train
        self.X_val = X_val
        self.y_val = y_val
    
    def get_parameters(self, config: Dict[str, Any]) -> List[np.ndarray]:
        """
        Get model parameters for sending to server.
        
        Args:
            config: Configuration from server
        
        Returns:
            List of model parameters as NumPy arrays
        """
        # Extract weights from agent's model
        weights = self.agent.get_model_weights()
        
        # Convert to list for Flower
        parameters = [v for v in weights.values()]
        
        return parameters
    
    def set_parameters(self, parameters: List[np.ndarray]) -> None:
        """
        Set model parameters from server.
        
        Args:
            parameters: Model parameters from server
        """
        # Convert list back to dictionary
        weights_dict = {}
        param_names = list(self.agent.model.named_parameters())
        
        for (name, _), param in zip(param_names, parameters):
            weights_dict[name] = param
        
        # Set agent's model weights
        self.agent.set_model_weights(weights_dict)
    
    def fit(
        self,
        parameters: List[np.ndarray],
        config: Dict[str, Any],
    ) -> Tuple[List[np.ndarray], int, Dict[str, Any]]:
        """
        Local training for one FL round.
        
        Args:
            parameters: Current model parameters from server
            config: Configuration dict from server (may include lr, epochs, etc.)
        
        Returns:
            Tuple of (updated_parameters, num_examples, metrics_dict)
        """
        # Set parameters from server
        self.set_parameters(parameters)
        
        # Train locally
        epochs = config.get('local_epochs', config.local_epochs)
        batch_size = config.get('batch_size', config.batch_size)
        
        train_results = self.agent.local_train(
            self.X_train,
            self.y_train,
            epochs=epochs,
            batch_size=batch_size,
            verbose=False,
        )
        
        # Get updated parameters
        updated_params = self.get_parameters({})
        
        # Return results
        return (
            updated_params,
            len(self.X_train),  # Number of examples
            {
                'accuracy': train_results['final_train_accuracy'],
                'epochs_trained': epochs,
            },
        )
    
    def evaluate(
        self,
        parameters: List[np.ndarray],
        config: Dict[str, Any],
    ) -> Tuple[float, int, Dict[str, Any]]:
        """
        Evaluate model on validation data.
        
        Args:
            parameters: Model parameters from server
            config: Configuration from server
        
        Returns:
            Tuple of (loss, num_examples, metrics_dict)
        """
        # Set parameters
        self.set_parameters(parameters)
        
        # No validation data available
        if self.X_val is None:
            return 0.0, len(self.X_train), {}
        
        # Evaluate
        eval_results = self.agent.evaluate(self.X_val, self.y_val)
        
        # Compute loss (inverse accuracy)
        loss = 1.0 - eval_results['accuracy']
        
        return (
            loss,
            len(self.X_val),
            {
                'val_accuracy': eval_results['accuracy'],
                'val_f1_score': eval_results['f1_score'],
            },
        )


def create_fl_client(
    agent: IoTAgent,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: Optional[np.ndarray] = None,
    y_val: Optional[np.ndarray] = None,
) -> FLClient:
    """
    Factory function to create FL client.
    
    Args:
        agent: IoTAgent instance
        X_train: Training data
        y_train: Training labels
        X_val: Optional validation data
        y_val: Optional validation labels
    
    Returns:
        FLClient instance
    """
    return FLClient(agent, X_train, y_train, X_val, y_val)
