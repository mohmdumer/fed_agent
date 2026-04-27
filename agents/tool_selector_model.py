"""
Tool Selector Model

Purpose:
--------
PyTorch neural network that learns which tool to select for each input.
The agent doesn't directly classify traffic; it learns a policy for which
tool is best suited for the input.

Architecture:
--------------
MLP with configurable hidden layers, ReLU activation, and dropout.
Input: Feature vector (D,)
Output: Logits over 4 tools (4,)

Features:
---------
- Flexible MLP architecture
- Training loop with loss tracking
- Probability predictions
- Model saving/loading
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from typing import Tuple, Dict, Any, Optional, List
import numpy as np
from pathlib import Path
from config import config


class ToolSelectorMLP(nn.Module):
    """
    Neural network for tool selection.
    
    Learns to select appropriate tools for input traffic patterns.
    """
    
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 128,
        num_layers: int = 3,
        num_tools: int = 4,
        dropout: float = 0.2,
        activation: str = "relu",
    ):
        """
        Initialize MLP.
        
        Args:
            input_dim: Input feature dimension
            hidden_dim: Hidden layer dimension
            num_layers: Number of hidden layers
            num_tools: Number of tools (output dimension)
            dropout: Dropout rate
            activation: Activation function ("relu", "elu", "tanh")
        """
        super().__init__()
        
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.num_tools = num_tools
        
        # Build layers
        layers = []
        
        # Input layer
        layers.append(nn.Linear(input_dim, hidden_dim))
        layers.append(self._get_activation(activation))
        layers.append(nn.Dropout(dropout))
        
        # Hidden layers
        for _ in range(num_layers - 1):
            layers.append(nn.Linear(hidden_dim, hidden_dim))
            layers.append(self._get_activation(activation))
            layers.append(nn.Dropout(dropout))
        
        # Output layer
        layers.append(nn.Linear(hidden_dim, num_tools))
        
        self.network = nn.Sequential(*layers)
    
    @staticmethod
    def _get_activation(name: str) -> nn.Module:
        """Get activation function."""
        if name.lower() == "relu":
            return nn.ReLU()
        elif name.lower() == "elu":
            return nn.ELU()
        elif name.lower() == "tanh":
            return nn.Tanh()
        else:
            return nn.ReLU()
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            x: Input tensor (batch_size, input_dim)
        
        Returns:
            Logits (batch_size, num_tools)
        """
        return self.network(x)
    
    def forward_with_probabilities(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass with softmax probabilities.
        
        Args:
            x: Input tensor
        
        Returns:
            Tuple of (logits, probabilities)
        """
        logits = self.forward(x)
        probabilities = torch.softmax(logits, dim=-1)
        return logits, probabilities


class ToolSelectorTrainer:
    """
    Trainer for tool selector model.
    
    Handles training loop, validation, and model management.
    """
    
    def __init__(
        self,
        model: ToolSelectorMLP,
        learning_rate: float = 0.001,
        weight_decay: float = 1e-5,
        device: str = None,
    ):
        """
        Initialize trainer.
        
        Args:
            model: Model to train
            learning_rate: Learning rate
            weight_decay: L2 regularization
            device: Device to use (cuda/cpu)
        """
        if device is None:
            device = config.device
        
        self.device = torch.device(device)
        self.model = model.to(self.device)
        
        self.optimizer = optim.Adam(
            self.model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay,
        )
        
        self.criterion = nn.CrossEntropyLoss()
        self.training_history = []
    
    def train_epoch(
        self,
        train_loader: DataLoader,
        epoch: int = 0,
    ) -> Dict[str, float]:
        from preprocessing import generate_tool_labels_for_data
        self.model.train()
        
        total_loss = 0
        total_correct = 0
        total_samples = 0
        
        for batch_x, batch_y in train_loader:
            batch_x = batch_x.to(self.device)
            # Dynamically map raw labels to tool labels for this batch
            batch_y_tools = generate_tool_labels_for_data(batch_y.cpu().numpy(), verbose=False)
            batch_y_tools = torch.from_numpy(batch_y_tools).long().to(self.device)
            
            # Forward pass
            logits = self.model(batch_x)
            loss = self.criterion(logits, batch_y_tools)
            
            # Backward pass
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            
            # Metrics
            total_loss += loss.item() * batch_x.size(0)
            predictions = torch.argmax(logits, dim=1)
            total_correct += (predictions == batch_y_tools).sum().item()
            total_samples += batch_x.size(0)
        
        avg_loss = total_loss / total_samples if total_samples > 0 else 0
        avg_accuracy = total_correct / total_samples if total_samples > 0 else 0
        
        return {
            'loss': avg_loss,
            'accuracy': avg_accuracy,
            'epoch': epoch,
        }
    
    def evaluate(self, eval_loader: DataLoader) -> Dict[str, float]:
        from preprocessing import generate_tool_labels_for_data
        self.model.eval()
        
        total_loss = 0
        total_correct = 0
        total_samples = 0
        
        with torch.no_grad():
            for batch_x, batch_y in eval_loader:
                batch_x = batch_x.to(self.device)
                batch_y_tools = generate_tool_labels_for_data(batch_y.cpu().numpy(), verbose=False)
                batch_y_tools = torch.from_numpy(batch_y_tools).long().to(self.device)
                
                logits = self.model(batch_x)
                loss = self.criterion(logits, batch_y_tools)
                
                total_loss += loss.item() * batch_x.size(0)
                predictions = torch.argmax(logits, dim=1)
                total_correct += (predictions == batch_y_tools).sum().item()
                total_samples += batch_x.size(0)
        
        avg_loss = total_loss / total_samples if total_samples > 0 else 0
        avg_accuracy = total_correct / total_samples if total_samples > 0 else 0
        
        return {
            'loss': avg_loss,
            'accuracy': avg_accuracy,
        }
    
    def train(
        self,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader] = None,
        epochs: int = 10,
        verbose: bool = True,
        patience: int = None,
        min_delta: float = None,
    ) -> Dict[str, Any]:
        """Train with early stopping.
        
        Args:
            train_loader: Training data loader
            val_loader: Optional validation data loader
            epochs: Maximum number of epochs
            verbose: Whether to print progress
            patience: Epochs without improvement before stopping (from config if None)
            min_delta: Minimum improvement threshold (from config if None)
        
        Returns:
            Training results with history
        """
        if patience is None:
            patience = config.early_stopping_patience
        if min_delta is None:
            min_delta = config.early_stopping_min_delta
        
        best_val_accuracy = 0
        best_train_loss = float('inf')
        epochs_without_improvement = 0
        
        for epoch in range(epochs):
            # Train
            train_metrics = self.train_epoch(train_loader, epoch)
            
            # Validate
            if val_loader:
                val_metrics = self.evaluate(val_loader)
            else:
                val_metrics = {}
            
            # Store history
            epoch_history = {
                'epoch': epoch,
                'train_loss': train_metrics['loss'],
                'train_accuracy': train_metrics['accuracy'],
                **{f'val_{k}': v for k, v in val_metrics.items()},
            }
            self.training_history.append(epoch_history)
            
            if verbose and (epoch + 1) % max(1, epochs // 10) == 0:
                print(f"Epoch {epoch + 1}/{epochs}: "
                      f"loss={train_metrics['loss']:.4f}, "
                      f"acc={train_metrics['accuracy']:.4f}", end="")
                if val_metrics:
                    print(f", val_acc={val_metrics['accuracy']:.4f}", end="")
                print()
            
            # Early stopping logic
            if val_loader and val_metrics:
                # Monitor validation accuracy
                if val_metrics['accuracy'] > best_val_accuracy + min_delta:
                    best_val_accuracy = val_metrics['accuracy']
                    epochs_without_improvement = 0
                else:
                    epochs_without_improvement += 1
            else:
                # Monitor train loss when no validation set
                if train_metrics['loss'] < best_train_loss - min_delta:
                    best_train_loss = train_metrics['loss']
                    epochs_without_improvement = 0
                else:
                    epochs_without_improvement += 1
            
            # Stop if patience exceeded
            if epochs_without_improvement >= patience and epoch >= 10:
                if verbose:
                    print(f"Early stopping at epoch {epoch + 1}: No improvement for {patience} epochs")
                break
        
        return {
            'status': 'trained',
            'epochs': epoch + 1,
            'max_epochs': epochs,
            'early_stopped': epochs_without_improvement >= patience,
            'final_train_accuracy': train_metrics['accuracy'],
            'best_val_accuracy': best_val_accuracy,
            'history': self.training_history,
        }
    
    def predict(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Make predictions.
        
        Args:
            X: Input features
        
        Returns:
            Tuple of (predictions, probabilities)
        """
        self.model.eval()
        
        X_tensor = torch.from_numpy(X).float().to(self.device)
        
        with torch.no_grad():
            logits, probabilities = self.model.forward_with_probabilities(X_tensor)
        
        predictions = torch.argmax(logits, dim=1).cpu().numpy()
        probabilities = probabilities.cpu().numpy()
        
        return predictions, probabilities
    
    def save(self, path: str) -> None:
        """Save model."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        
        torch.save({
            'model_state': self.model.state_dict(),
            'config': {
                'input_dim': self.model.input_dim,
                'hidden_dim': self.model.hidden_dim,
                'num_layers': self.model.num_layers,
                'num_tools': self.model.num_tools,
            },
        }, path)
        print(f"Saved model to {path}")
    
    def load(self, path: str) -> None:
        """Load model."""
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Model not found at {path}")
        
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state'])
        print(f"Loaded model from {path}")
