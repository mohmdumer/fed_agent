"""
Training Package

Modules:
- train_tools: Train individual tools offline
- train_local: Local agent training
- evaluate: Comprehensive evaluation
"""

from .train_tools import train_and_save_tools, load_trained_tools
from .train_local import (
    create_agents,
    train_local_agent,
    train_all_agents_local,
    create_client_splits_from_data,
)
from .evaluate import (
    evaluate_agent_tool_selection,
    evaluate_all_agents,
    evaluate_fl_convergence,
    compare_pre_post_fl,
    print_evaluation_report,
)

__all__ = [
    # Tool training
    "train_and_save_tools",
    "load_trained_tools",
    # Agent training
    "create_agents",
    "train_local_agent",
    "train_all_agents_local",
    "create_client_splits_from_data",
    # Evaluation
    "evaluate_agent_tool_selection",
    "evaluate_all_agents",
    "evaluate_fl_convergence",
    "compare_pre_post_fl",
    "print_evaluation_report",
]
