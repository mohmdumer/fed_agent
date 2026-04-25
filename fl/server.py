"""
Federated Learning Server

Purpose:
--------
Orchestrate federated learning training across multiple clients.
Coordinates:
- Client selection
- Model aggregation
- Evaluation
- Round coordination

Features:
---------
- Multi-round FL training
- Configurable parameters
- Result tracking
- Convergence monitoring
"""

from typing import Dict, List, Optional, Any
import flwr as fl
from config import config
from fl.strategy import create_strategy, FedAvgStrategy


class FLServer:
    """
    Federated learning server orchestrator.
    
    Coordinates FL training across multiple clients.
    """
    
    def __init__(
        self,
        num_clients: int = None,
        num_rounds: int = None,
        server_address: str = "localhost:8080",
    ):
        """
        Initialize FL server.
        
        Args:
            num_clients: Number of clients (default from config)
            num_rounds: Number of FL rounds (default from config)
            server_address: Server address
        """
        self.num_clients = num_clients or config.num_clients
        self.num_rounds = num_rounds or config.num_rounds
        self.server_address = server_address
        self.strategy: Optional[FedAvgStrategy] = None
        self.history: Dict[str, Any] = {}
    
    def start(
        self,
        server_address: Optional[str] = None,
        config_dict: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Start federated learning training.
        
        Args:
            server_address: Server address (default from init)
            config_dict: Configuration dictionary
        
        Returns:
            Training history and results
        """
        if server_address is None:
            server_address = self.server_address
        
        if config_dict is None:
            config_dict = {}
        
        # Create strategy
        self.strategy = create_strategy(self.num_clients, self.num_rounds)
        
        # Start server
        print(f"\nStarting FL Server on {server_address}")
        print(f"Clients: {self.num_clients}, Rounds: {self.num_rounds}")
        
        try:
            history = fl.server.start_server(
                server_address=server_address,
                config=fl.server.ServerConfig(
                    num_rounds=self.num_rounds,
                ),
                strategy=self.strategy,
            )
            
            # Store results
            self.history = {
                'history': history,
                'metrics': self.strategy.get_metrics_history(),
            }
            
            return self.history
        
        except Exception as e:
            print(f"Error starting FL server: {e}")
            raise
    
    def get_results(self) -> Dict[str, Any]:
        """Get FL results."""
        return self.history
    
    def __repr__(self) -> str:
        """String representation."""
        return (f"FLServer(clients={self.num_clients}, "
                f"rounds={self.num_rounds}, "
                f"address={self.server_address})")
