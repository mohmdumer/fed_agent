"""
Local Training Module

Purpose:
--------
Coordinate local training for agents before federated learning.
Each agent trains on its local data to establish baseline performance.

Features:
---------
- Create and configure agents
- Distribute data to clients
- Local training
- Baseline evaluation
"""

from typing import Dict, List, Tuple, Any, Optional
import numpy as np
from config import config
from agents import IoTAgent
from preprocessing import generate_tool_labels_for_data, create_client_splits
from training.train_tools import load_trained_tools


def create_agents(
    num_agents: int = None,
) -> List[IoTAgent]:
    """
    Create IoT agents.
    
    Args:
        num_agents: Number of agents (default from config)
    
    Returns:
        List of IoTAgent instances
    """
    if num_agents is None:
        num_agents = config.num_clients
    
    agents = []
    for agent_id in range(num_agents):
        agent = IoTAgent(agent_id=agent_id)
        
        # Create and register tools
        tools_dict = load_trained_tools()
        for tool_id, tool in tools_dict.items():
            agent.executor.register_tool(tool_id, tool)
        
        agents.append(agent)
    
    return agents


def train_local_agent(
    agent: IoTAgent,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: Optional[np.ndarray] = None,
    y_test: Optional[np.ndarray] = None,
    epochs: int = None,
    verbose: bool = True,
) -> Dict[str, Any]:
    """
    Train a single agent locally.
    
    Args:
        agent: Agent to train
        X_train: Training features
        y_train: Training labels
        X_test: Optional test features
        y_test: Optional test labels
        epochs: Number of epochs (default from config)
        verbose: Whether to print progress
    
    Returns:
        Training results
    """
    if epochs is None:
        epochs = config.local_epochs
    
    # Train on local data
    train_results = agent.local_train(
        X_train, y_train,
        epochs=epochs,
        batch_size=config.batch_size,
        verbose=verbose,
    )
    
    # Evaluate if test data provided
    if X_test is not None:
        eval_results = agent.evaluate(X_test, y_test)
        train_results.update({f'test_{k}': v for k, v in eval_results.items()})
        if verbose:
            print(f"    Test Accuracy: {eval_results['accuracy']:.4f}")
    
    return train_results


def train_all_agents_local(
    agents: List[IoTAgent],
    client_splits: Dict[int, Dict[str, np.ndarray]],
    tool_labels: Dict[int, np.ndarray],
    X_test: Optional[np.ndarray] = None,
    y_test: Optional[np.ndarray] = None,
    verbose: bool = True,
) -> Dict[int, Dict[str, Any]]:
    """
    Train all agents locally before FL.
    
    Args:
        agents: List of agents
        client_splits: Data splits for each client
        tool_labels: Tool labels for each client
        X_test: Optional global test set
        y_test: Optional global test labels
        verbose: Whether to print progress
    
    Returns:
        Dictionary of agent_id -> training results
    """
    if verbose:
        print("\n" + "="*60)
        print("LOCAL TRAINING PHASE")
        print("="*60)
    
    results = {}
    
    for agent in agents:
        client_id = agent.agent_id
        
        if client_id not in client_splits:
            print(f"Warning: No data for agent {client_id}")
            continue
        
        # Get agent's data
        data = client_splits[client_id]
        X_train = data['X']
        y_train = data['y']
        
        if verbose:
            print(f"\nAgent {client_id}: {len(X_train)} samples, {np.unique(y_train)} classes")
        
        # Train
        train_results = train_local_agent(
            agent, X_train, y_train,
            X_test=X_test, y_test=y_test,
            epochs=config.local_epochs,
            verbose=verbose,
        )
        
        results[client_id] = train_results
    
    if verbose:
        print("\n" + "-"*60)
        print("Local Training Complete")
    
    return results


def create_client_splits_from_data(
    X_train: np.ndarray,
    y_train: np.ndarray,
    device_ids: np.ndarray = None,
    distribution: str = "non_iid",
    num_clients: int = None,
) -> Dict[int, Dict[str, np.ndarray]]:
    """
    Create client data splits from training data.
    
    Args:
        X_train: Training features
        y_train: Training labels
        device_ids: Optional device IDs
        distribution: "iid", "non_iid", or "by_device"
        num_clients: Number of clients (default from config)
    
    Returns:
        Dictionary of client_id -> data split
    
    Example:
        >>> splits = create_client_splits_from_data(X, y, distribution="non_iid")
        >>> X_client_0 = splits[0]['X']
    """
    if num_clients is None:
        num_clients = config.num_clients
    
    return create_client_splits(
        X_train, y_train, device_ids,
        distribution=distribution,
        num_clients=num_clients,
    )
