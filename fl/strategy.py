"""
Federated Learning Strategy

Purpose:
--------
FedAvg aggregation strategy for federated learning.
Handles:
- Parameter aggregation
- Client sampling
- Evaluation
- Convergence tracking

Features:
---------
- Weighted averaging by sample count
- Metric aggregation
- Training/evaluation hooks
- History tracking
"""

from typing import Callable, Dict, List, Optional, Tuple, Any
import flwr as fl
from flwr.server.strategy import FedAvg
import numpy as np


class FedAvgStrategy(FedAvg):
    """
    Federated Averaging strategy with enhanced tracking.
    
    Extends Flower's FedAvg with:
    - Comprehensive metric tracking
    - Custom aggregation hooks
    - Convergence analysis
    """
    
    def __init__(
        self,
        fraction_fit: float = 0.8,
        fraction_evaluate: float = 0.8,
        min_fit_clients: int = 2,
        min_evaluate_clients: int = 2,
        min_available_clients: int = 2,
        initial_parameters: Optional[fl.common.Parameters] = None,
    ):
        """
        Initialize strategy.
        
        Args:
            fraction_fit: Fraction of clients to sample for training
            fraction_evaluate: Fraction for evaluation
            min_fit_clients: Minimum clients for training round
            min_evaluate_clients: Minimum clients for evaluation
            min_available_clients: Minimum available clients required
            initial_parameters: Initial model parameters
        """
        super().__init__(
            fraction_fit=fraction_fit,
            fraction_evaluate=fraction_evaluate,
            min_fit_clients=min_fit_clients,
            min_evaluate_clients=min_evaluate_clients,
            min_available_clients=min_available_clients,
            initial_parameters=initial_parameters,
        )
        
        # Track metrics over rounds
        self.fit_metrics_history: List[Dict[str, float]] = []
        self.evaluate_metrics_history: List[Dict[str, float]] = []
    
    def aggregate_fit(
        self,
        server_round: int,
        results: List[Tuple[fl.server.client_proxy.ClientProxy, fl.common.FitRes]],
        failures: List[Union[Tuple[fl.server.client_proxy.ClientProxy, fl.common.FitRes], BaseException]],
    ) -> Tuple[Optional[fl.common.Parameters], Dict[str, fl.common.Scalar]]:
        """
        Aggregate training results.
        
        Args:
            server_round: Current round
            results: Results from clients
            failures: Failed client results
        
        Returns:
            Aggregated parameters and metrics
        """
        # Call parent aggregation
        aggregated_parameters, aggregated_metrics = super().aggregate_fit(
            server_round, results, failures
        )
        
        # Track metrics
        if aggregated_metrics:
            self.fit_metrics_history.append({
                'round': server_round,
                **aggregated_metrics,
            })
            
            if len(self.fit_metrics_history) % 1 == 0:
                print(f"Round {server_round}: fit metrics = {aggregated_metrics}")
        
        return aggregated_parameters, aggregated_metrics
    
    def aggregate_evaluate(
        self,
        server_round: int,
        results: List[Tuple[fl.server.client_proxy.ClientProxy, fl.common.EvaluateRes]],
        failures: List[Union[Tuple[fl.server.client_proxy.ClientProxy, BaseException], BaseException]],
    ) -> Tuple[Optional[float], Dict[str, fl.common.Scalar]]:
        """
        Aggregate evaluation results.
        
        Args:
            server_round: Current round
            results: Evaluation results from clients
            failures: Failed evaluations
        
        Returns:
            Aggregated loss and metrics
        """
        # Call parent aggregation
        aggregated_loss, aggregated_metrics = super().aggregate_evaluate(
            server_round, results, failures
        )
        
        # Track metrics
        if aggregated_metrics:
            self.evaluate_metrics_history.append({
                'round': server_round,
                'loss': aggregated_loss,
                **aggregated_metrics,
            })
            
            print(f"Round {server_round}: evaluate metrics = loss={aggregated_loss:.4f}, {aggregated_metrics}")
        
        return aggregated_loss, aggregated_metrics
    
    def get_metrics_history(self) -> Dict[str, List[Dict[str, float]]]:
        """Get complete metrics history."""
        return {
            'fit_metrics': self.fit_metrics_history,
            'evaluate_metrics': self.evaluate_metrics_history,
        }


def create_strategy(
    num_clients: int,
    num_rounds: int,
    initial_parameters: Optional[fl.common.Parameters] = None,
) -> FedAvgStrategy:
    """
    Create FL strategy.
    
    Args:
        num_clients: Total number of clients
        num_rounds: Total FL rounds (for planning)
        initial_parameters: Initial model parameters
    
    Returns:
        FedAvgStrategy instance
    """
    # Calculate fractions
    min_fit = max(2, int(num_clients * 0.8))
    min_eval = max(2, int(num_clients * 0.8))
    min_avail = num_clients
    
    strategy = FedAvgStrategy(
        fraction_fit=0.8,
        fraction_evaluate=0.8,
        min_fit_clients=min_fit,
        min_evaluate_clients=min_eval,
        min_available_clients=min_avail,
        initial_parameters=initial_parameters,
    )
    
    return strategy
