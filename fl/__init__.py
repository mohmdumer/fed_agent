"""
Federated Learning Package

Modules:
- client: FLClient for Flower-based FL
- server: FLServer orchestration
- strategy: FedAvg aggregation strategy
"""

from .client import FLClient, create_fl_client
from .server import FLServer
from .strategy import FedAvgStrategy, create_strategy

__all__ = [
    "FLClient",
    "create_fl_client",
    "FLServer",
    "FedAvgStrategy",
    "create_strategy",
]
